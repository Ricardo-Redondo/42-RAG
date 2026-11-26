from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path
from threading import Lock
from fastapi import FastAPI, HTTPException, Query
from pydantic import Field
from src.pipeline import Pipeline
from src.config import Config
from src.errors import RAGError
from src.models import RagDataset, UnansweredQuestion, \
    StudentSearchResults, StudentSearchResultsAndAnswer


class AnswerRequest(UnansweredQuestion):
    """Body of POST /answer: a question (question_id optional) and k."""
    k: int = Field(default=10, ge=0)


class Server:
    """Local HTTP API and web page, on top of the same Pipeline as the CLI."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline: Pipeline = pipeline
        self.config: Config = self.pipeline.config
        # next to this file, so it works from any folder
        self.server_asset_dir: Path = Path(__file__).parent / "server"
        # no search while the index files are being rewritten
        self.index_lock = Lock()
        # the model answers one question at a time
        self.generation_lock = Lock()

        self.app = FastAPI()
        self.app.mount(
            "/static", StaticFiles(directory=self.server_asset_dir),
            name="static")
        self.app.add_api_route("/", self.root, methods=["GET"])
        self.app.add_api_route("/search", self.search, methods=["GET"])
        self.app.add_api_route(
            "/search_dataset", self.search_dataset, methods=["POST"])
        self.app.add_api_route("/answer", self.answer, methods=["POST"])
        self.app.add_api_route("/index", self.index, methods=["POST"])
        self.app.add_api_route("/health", self.health, methods=["GET", "HEAD"])

    def root(self) -> FileResponse:
        """GET /: the web page."""
        path = self.server_asset_dir / "server.html"
        return FileResponse(path)

    def search(
            self,
            query: str = Query(min_length=1),
            k: int = Query(default=10, ge=0)
    ) -> StudentSearchResults:
        """GET /search?query=...&k=...: the top-k sources for one question."""
        return self.retrieve(
            RagDataset(rag_questions=[UnansweredQuestion(question=query)]), k)

    def search_dataset(
            self,
            dataset: RagDataset,
            k: int = Query(default=10, ge=0)
    ) -> StudentSearchResults:
        """POST /search_dataset?k=... with a dataset: sources of each one."""
        return self.retrieve(dataset, k)

    def answer(self, request: AnswerRequest) -> StudentSearchResultsAndAnswer:
        """POST /answer with {"question": ..., "k": ...}: sources + answer."""
        question = UnansweredQuestion(
            question_id=request.question_id, question=request.question)
        results = self.retrieve(
            RagDataset(rag_questions=[question]), request.k)
        try:
            with self.generation_lock:
                return self.pipeline.generator.answer(results)
        except RAGError as e:
            raise HTTPException(status_code=500, detail=str(e))

    def index(self) -> dict[str, int]:
        """POST /index: build the index from raw_path, return the chunks."""
        try:
            with self.generation_lock, self.index_lock:
                # forget the old index, the next search loads the new one
                self.pipeline.retriever.retriever = None
                self.pipeline.generator.files.clear()
                n_chunks = self.pipeline.index()
        except RAGError as e:
            # no raw data, or no files to index: the server can't fix it
            raise HTTPException(status_code=409, detail=str(e))
        return {"chunks": n_chunks}

    def health(self) -> dict[str, str]:
        """Can the server do its job? 200 if yes, 503 if not."""
        has_index = self.pipeline.retriever.has_index()
        has_raw = Path(self.config.raw_path).is_dir()

        if not has_index and not has_raw:
            raise HTTPException(
                status_code=503,
                detail=f"No index and no raw data in '{self.config.raw_path}'")

        return {
            "status": "ok",
            "index": "ready" if has_index else "missing",
            "raw_data": "ready" if has_raw else "missing",
        }

    def retrieve(self, dataset: RagDataset, k: int) -> StudentSearchResults:
        """Search, 409 if there is no index yet, 500 if it is unreadable."""
        retriever = self.pipeline.retriever
        try:
            with self.index_lock:
                return retriever.retrieve(dataset, k)
        except RAGError as e:
            code = 500 if retriever.has_index() else 409
            raise HTTPException(status_code=code, detail=str(e))
