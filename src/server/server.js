// ---------- elements of the page ----------

const byId = (id) => document.getElementById(id);

const tools = byId("tools");
const indexButton = byId("index-button");
const indexStatus = byId("index-status");

const searchQuery = byId("search-query");
const searchK = byId("search-k");
const searchButton = byId("search-button");
const searchStatus = byId("search-status");
const searchResults = byId("search-results");

const answerQuery = byId("answer-query");
const answerK = byId("answer-k");
const answerButton = byId("answer-button");
const answerStatus = byId("answer-status");
const answerResults = byId("answer-results");

const datasetFile = byId("dataset-file");
const datasetK = byId("dataset-k");
const datasetSearchButton = byId("dataset-search-button");
const datasetAnswerButton = byId("dataset-answer-button");
const datasetCancelButton = byId("dataset-cancel-button");
const datasetDownloadButton = byId("dataset-download-button");
const datasetProgress = byId("dataset-progress");
const datasetStatus = byId("dataset-status");
const datasetResults = byId("dataset-results");

// ---------- talking to the server ----------

// fetch + JSON. Any problem becomes an Error with a message for the user.
async function request(url, options) {
    let response;
    try {
        response = await fetch(url, options);
    } catch (error) {
        if (error.name === "AbortError") {
            throw error;
        }
        throw new Error("Cannot reach the server, is it still running?");
    }
    if (response.ok) {
        return await response.json();
    }
    // 4xx / 5xx: FastAPI sends {"detail": ...}, a list when it is a 422
    const data = await response.json().catch(() => null);
    const detail = data && data.detail;
    if (typeof detail === "string") {
        throw new Error(detail);
    }
    if (Array.isArray(detail) && detail.length > 0) {
        const where = detail[0].loc.slice(1).join(" > ");
        throw new Error(`Invalid ${where}: ${detail[0].msg}`);
    }
    throw new Error(`The server failed (error ${response.status})`);
}

function postJson(url, body, signal) {
    return request(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: signal,
    });
}

function search(query, k) {
    return request(`/search?${new URLSearchParams({ query: query, k: k })}`);
}

function searchDataset(dataset, k, signal) {
    return postJson(`/search_dataset?k=${k}`, dataset, signal);
}

function answer(body, signal) {
    return postJson("/answer", body, signal);
}

// ---------- updating the page ----------

// kind: "", "ok" or "error" (the CSS picks the color)
function setStatus(element, text, kind = "") {
    element.textContent = text;
    element.classList.remove("ok", "error");
    if (kind) {
        element.classList.add(kind);
    }
}

// textContent and not innerHTML: the text is shown as it is, never run as HTML
function makeElement(tag, className, text) {
    const element = document.createElement(tag);
    element.className = className;
    element.textContent = text;
    return element;
}

function appendSources(box, sources) {
    if (sources.length === 0) {
        box.append(makeElement("p", "status", "No relevant sources found."));
    }
    for (const source of sources) {
        const range = `characters ${source.first_character_index}`
            + ` to ${source.last_character_index}`;
        const item = makeElement("div", "source", "");
        item.append(
            makeElement("div", "path", source.file_path),
            makeElement("div", "range", range));
        box.append(item);
    }
}

// one question of a dataset, closed until it is clicked
function appendQuestion(box, result) {
    const item = makeElement("details", "question", "");
    item.append(makeElement("summary", "", result.question));
    if (result.answer !== undefined) {
        item.append(makeElement("div", "answer", result.answer));
    }
    appendSources(item, result.retrieved_sources);
    box.append(item);
}

function readQuestion(input) {
    const query = input.value.trim();
    if (query === "") {
        throw new Error("Type a question first.");
    }
    return query;
}

function readK(input) {
    // .value is always a string, and "" when it is not a number
    const k = Number(input.value);
    if (input.value === "" || !Number.isInteger(k) || k < 0) {
        throw new Error("k must be a whole number, 0 or more.");
    }
    return k;
}

// ---------- tabs ----------

const tabs = ["search", "answer", "dataset"];

function showTab(name) {
    for (const tab of tabs) {
        byId(`${tab}-view`).hidden = tab !== name;
        byId(`${tab}-tab`).classList.toggle("active", tab === name);
    }
}

// ---------- index ----------

async function checkHealth() {
    try {
        const data = await request("/health");
        const ready = data.index === "ready";
        tools.disabled = !ready;
        indexButton.disabled = data.raw_data !== "ready";
        if (ready) {
            setStatus(indexStatus, "Index ready", "ok");
        } else {
            setStatus(indexStatus, "No index yet: click Index");
        }
    } catch (error) {
        setStatus(indexStatus, error.message, "error");
    }
}

async function runIndex() {
    indexButton.disabled = true;
    tools.disabled = true;
    setStatus(indexStatus, "Indexing...");
    try {
        const data = await request("/index", { method: "POST" });
        tools.disabled = false;
        indexButton.disabled = false;
        setStatus(indexStatus, `Indexed ${data.chunks} chunks`, "ok");
    } catch (error) {
        // the old index may still be there
        indexButton.disabled = false;
        await checkHealth();
        setStatus(indexStatus, error.message, "error");
    }
}

// ---------- one question ----------

async function runSearch() {
    if (searchButton.disabled) {
        return;
    }
    searchButton.disabled = true;
    searchResults.textContent = "";
    try {
        const query = readQuestion(searchQuery);
        const k = readK(searchK);
        setStatus(searchStatus, "Searching...");
        const data = await search(query, k);
        setStatus(searchStatus, "");
        appendSources(searchResults, data.search_results[0].retrieved_sources);
    } catch (error) {
        setStatus(searchStatus, error.message, "error");
    }
    searchButton.disabled = false;
}

async function runAnswer() {
    if (answerButton.disabled) {
        return;
    }
    answerButton.disabled = true;
    answerResults.textContent = "";
    try {
        const question = readQuestion(answerQuery);
        const k = readK(answerK);
        setStatus(answerStatus,
            "Answering... (about 20 s, more for the first question)");
        const data = await answer({ question: question, k: k });
        const result = data.search_results[0];
        setStatus(answerStatus, "");
        answerResults.append(
            makeElement("div", "answer", result.answer),
            makeElement("h3", "", "Retrieved sources"));
        appendSources(answerResults, result.retrieved_sources);
    } catch (error) {
        setStatus(answerStatus, error.message, "error");
    }
    answerButton.disabled = false;
}

// ---------- dataset ----------

let datasetRun = null;       // the AbortController of the current run
let datasetOutput = null;    // { name, content }: what Download saves

// the file is read by the browser, only its questions go to the server
async function readDataset() {
    const file = datasetFile.files[0];
    if (file === undefined) {
        throw new Error("Choose a dataset file first.");
    }
    let dataset;
    try {
        dataset = JSON.parse(await file.text());
    } catch (error) {
        throw new Error(`${file.name} is not a valid JSON file.`);
    }
    if (!dataset || !Array.isArray(dataset.rag_questions)) {
        throw new Error(`${file.name} is not a dataset: no "rag_questions".`);
    }
    if (dataset.rag_questions.length === 0) {
        throw new Error(`${file.name} has no questions.`);
    }
    return { name: file.name, dataset: dataset };
}

function setDatasetRunning(running) {
    datasetFile.disabled = running;
    datasetK.disabled = running;
    datasetSearchButton.disabled = running;
    datasetAnswerButton.disabled = running;
    indexButton.disabled = running;
    datasetCancelButton.hidden = !running;
    datasetProgress.hidden = !running;
}

// what Search all and Answer all have in common
async function runDataset(prefix, work) {
    datasetRun = new AbortController();
    datasetOutput = null;
    datasetResults.textContent = "";
    datasetDownloadButton.hidden = true;
    datasetProgress.removeAttribute("value");
    setDatasetRunning(true);
    const results = [];
    let k = 0;
    try {
        setStatus(datasetStatus, "Reading the file...");
        k = readK(datasetK);
        const { name, dataset } = await readDataset();
        datasetOutput = {
            name: `${prefix}_${name}`,
            content: { search_results: results, k: k },
        };
        await work(dataset, k, results, datasetRun.signal);
        setStatus(datasetStatus, `Done: ${results.length} questions`, "ok");
    } catch (error) {
        if (error.name === "AbortError") {
            setStatus(datasetStatus,
                `Cancelled after ${results.length} questions`);
        } else {
            setStatus(datasetStatus, error.message, "error");
        }
    }
    setDatasetRunning(false);
    datasetRun = null;
    datasetDownloadButton.hidden = results.length === 0;
}

// fast: one request for everything
async function searchAll(dataset, k, results, signal) {
    setStatus(datasetStatus, "Searching...");
    const data = await searchDataset(dataset, k, signal);
    for (const result of data.search_results) {
        results.push(result);
        appendQuestion(datasetResults, result);
    }
}

// slow: one request per question, so it can show progress and be cancelled
async function answerAll(dataset, k, results, signal) {
    const questions = dataset.rag_questions;
    const start = performance.now();
    datasetProgress.max = questions.length;
    for (const item of questions) {
        const done = results.length;
        let left = "";
        if (done > 0) {
            const perQuestion = (performance.now() - start) / done;
            const minutes = perQuestion * (questions.length - done) / 60000;
            left = `, about ${Math.ceil(minutes)} min left`;
        }
        datasetProgress.value = done;
        setStatus(datasetStatus,
            `Answering ${done + 1} / ${questions.length}${left}`);
        // a missing question_id is left out: the server makes one
        const body = {
            question_id: item.question_id, question: item.question, k: k };
        const data = await answer(body, signal);
        results.push(data.search_results[0]);
        appendQuestion(datasetResults, data.search_results[0]);
    }
}

function download() {
    const text = JSON.stringify(datasetOutput.content, null, 2);
    const blob = new Blob([text], { type: "application/json" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = datasetOutput.name;
    link.click();
    // later: the browser may still be reading it
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

// ---------- events ----------

function onEnter(input, action) {
    input.addEventListener("keydown", (event) => {
        if (event.key === "Enter") {
            action();
        }
    });
}

for (const tab of tabs) {
    byId(`${tab}-tab`).addEventListener("click", () => showTab(tab));
}

indexButton.addEventListener("click", runIndex);

searchButton.addEventListener("click", runSearch);
onEnter(searchQuery, runSearch);
onEnter(searchK, runSearch);

answerButton.addEventListener("click", runAnswer);
onEnter(answerQuery, runAnswer);
onEnter(answerK, runAnswer);

datasetSearchButton.addEventListener("click",
    () => runDataset("search_results", searchAll));
datasetAnswerButton.addEventListener("click",
    () => runDataset("answers", answerAll));
datasetCancelButton.addEventListener("click", () => datasetRun.abort());
datasetDownloadButton.addEventListener("click", download);

// leaving the page would lose a run in progress: the browser asks first
window.addEventListener("beforeunload", (event) => {
    if (datasetRun !== null) {
        event.preventDefault();
    }
});

// ---------- start ----------

checkHealth();
