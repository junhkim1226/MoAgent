const state = {
  inputMode: "sample",
  activeJobId: null,
  activeJob: null,
  pollTimer: null,
  statusTimer: null,
  modelTouched: false,
  jobStatuses: {},
  jobStatusesInitialized: false,
  cellLines: [],
  consoleCollapsed: false,
  selectedArtifactPath: "",
};

const $ = (id) => document.getElementById(id);

const MODEL_OPTIONS = {
  openai: [
    "gpt-4.1",
    "gpt-4.1-mini",
    "gpt-4o",
    "gpt-4o-mini",
  ],
  google: [
    "gemini-1.5-pro",
    "gemini-2.0-flash",
    "gemini-1.5-flash",
  ],
  bizrouter: [
    "openai/gpt-4.1",
    "openai/gpt-4.1-mini",
    "openai/gpt-4o-mini",
    "google/gemini-2.0-flash",
  ],
};

function setText(id, text) {
  const node = $(id);
  if (node) {
    node.textContent = text;
  }
}

function setIfEmpty(id, value) {
  const node = $(id);
  if (node && value && !node.value) {
    node.value = value;
  }
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = {};
  }
  if (!response.ok) {
    throw new Error(payload.error || `Request failed: ${response.status}`);
  }
  return payload;
}

function toast(message, type = "info") {
  const region = $("toastRegion");
  const node = document.createElement("div");
  node.className = `toast ${type === "error" ? "error" : ""}`;
  node.textContent = message;
  region.appendChild(node);
  window.setTimeout(() => node.remove(), 4200);
}

function observeJobStatus(job, silent = false) {
  if (!job || !job.id) return;
  const previous = state.jobStatuses[job.id];
  const current = job.status || "";
  state.jobStatuses[job.id] = current;
  if (silent || !previous || previous === current) return;
  const wasActive = ["queued", "running", "stopping"].includes(previous);
  if (!wasActive) return;
  if (current === "completed") {
    toast(`Job completed: ${job.title || job.id}`);
  } else if (current === "failed") {
    toast(`Job failed: ${job.title || job.id}`, "error");
  }
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function basename(path) {
  return (path || "").split(/[\\/]/).pop() || path || "";
}

function extension(path) {
  const name = basename(path).toLowerCase();
  const index = name.lastIndexOf(".");
  return index >= 0 ? name.slice(index) : "";
}

function clearNode(node) {
  while (node.firstChild) {
    node.removeChild(node.firstChild);
  }
}

function appendTextElement(parent, tagName, text, className = "") {
  const node = document.createElement(tagName);
  if (className) node.className = className;
  node.textContent = text;
  parent.appendChild(node);
  return node;
}

function appendRawDetails(parent, content) {
  const details = document.createElement("details");
  details.className = "raw-details";
  const summary = document.createElement("summary");
  summary.textContent = "Raw text";
  const pre = document.createElement("pre");
  pre.className = "raw-preview";
  pre.textContent = content || "";
  details.append(summary, pre);
  parent.appendChild(details);
}

function splitCsvLineAware(text, delimiter, maxRows = 100) {
  const rows = [];
  let row = [];
  let field = "";
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    const next = text[index + 1];
    if (char === '"') {
      if (quoted && next === '"') {
        field += '"';
        index += 1;
      } else {
        quoted = !quoted;
      }
    } else if (char === delimiter && !quoted) {
      row.push(field);
      field = "";
    } else if ((char === "\n" || char === "\r") && !quoted) {
      if (char === "\r" && next === "\n") index += 1;
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
      if (rows.length >= maxRows) break;
    } else {
      field += char;
    }
  }
  if (rows.length < maxRows && (field || row.length)) {
    row.push(field);
    rows.push(row);
  }
  return rows;
}

function renderTablePreview(parent, content, path) {
  const firstLine = (content || "").split(/\r?\n/, 1)[0] || "";
  const delimiter = extension(path) === ".tsv" || firstLine.split("\t").length > firstLine.split(",").length ? "\t" : ",";
  const rows = splitCsvLineAware(content || "", delimiter, 101).filter((row) => row.some((cell) => cell.trim()));
  const wrapper = document.createElement("div");
  wrapper.className = "table-preview-wrap";
  if (!rows.length) {
    appendTextElement(wrapper, "div", "No rows found.", "summary-empty");
    parent.appendChild(wrapper);
    return;
  }
  const table = document.createElement("table");
  table.className = "preview-table";
  const header = rows[0];
  const thead = document.createElement("thead");
  const headerRow = document.createElement("tr");
  for (const cell of header) {
    appendTextElement(headerRow, "th", cell || "-");
  }
  thead.appendChild(headerRow);
  table.appendChild(thead);
  const tbody = document.createElement("tbody");
  for (const row of rows.slice(1)) {
    const tr = document.createElement("tr");
    for (let index = 0; index < header.length; index += 1) {
      appendTextElement(tr, "td", row[index] || "");
    }
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  wrapper.appendChild(table);
  if (rows.length >= 101) {
    appendTextElement(wrapper, "div", "Showing first 100 rows.", "preview-note");
  }
  parent.appendChild(wrapper);
}

function looksDelimitedTable(content) {
  const lines = (content || "").split(/\r?\n/).filter((line) => line.trim()).slice(0, 3);
  if (lines.length < 2 || lines[0].includes("|")) return false;
  const commaCounts = lines.map((line) => line.split(",").length);
  const tabCounts = lines.map((line) => line.split("\t").length);
  const commaLike = commaCounts[0] > 2 && commaCounts.every((count) => Math.abs(count - commaCounts[0]) <= 1);
  const tabLike = tabCounts[0] > 2 && tabCounts.every((count) => Math.abs(count - tabCounts[0]) <= 1);
  return commaLike || tabLike;
}

function isObjectTable(value) {
  return Array.isArray(value) && value.length && value.every((item) => item && typeof item === "object" && !Array.isArray(item));
}

function renderJsonValue(value, depth = 0) {
  if (value === null || typeof value !== "object") {
    const scalar = document.createElement("span");
    scalar.className = `json-scalar ${typeof value}`;
    scalar.textContent = JSON.stringify(value);
    return scalar;
  }

  const details = document.createElement("details");
  details.className = "json-node";
  details.open = depth < 2;
  const entries = Array.isArray(value) ? value.map((item, index) => [String(index), item]) : Object.entries(value);
  const summary = document.createElement("summary");
  summary.textContent = Array.isArray(value) ? `Array [${value.length}]` : `Object {${entries.length}}`;
  details.appendChild(summary);

  for (const [key, child] of entries.slice(0, 80)) {
    const row = document.createElement("div");
    row.className = "json-row";
    appendTextElement(row, "span", key, "json-key");
    row.appendChild(renderJsonValue(child, depth + 1));
    details.appendChild(row);
  }
  if (entries.length > 80) {
    appendTextElement(details, "div", `${entries.length - 80} more entries hidden.`, "preview-note");
  }
  return details;
}

function renderJsonPreview(parent, content) {
  let parsed;
  try {
    parsed = JSON.parse(content || "null");
  } catch {
    appendTextElement(parent, "div", "Could not parse JSON. Showing raw text below.", "summary-empty");
    appendRawDetails(parent, content);
    return;
  }

  if (isObjectTable(parsed)) {
    const keys = Array.from(new Set(parsed.slice(0, 50).flatMap((item) => Object.keys(item)))).slice(0, 16);
    const rows = [keys, ...parsed.slice(0, 50).map((item) => keys.map((key) => {
      const value = item[key];
      return value && typeof value === "object" ? JSON.stringify(value) : String(value ?? "");
    }))];
    renderTableRows(parent, rows, parsed.length > 50 ? `Showing first 50 of ${parsed.length} records.` : "");
    return;
  }

  const wrapper = document.createElement("div");
  wrapper.className = "json-preview";
  wrapper.appendChild(renderJsonValue(parsed));
  parent.appendChild(wrapper);
}

function renderTableRows(parent, rows, note = "") {
  const wrapper = document.createElement("div");
  wrapper.className = "table-preview-wrap";
  const table = document.createElement("table");
  table.className = "preview-table";
  const thead = document.createElement("thead");
  const headRow = document.createElement("tr");
  for (const cell of rows[0] || []) {
    appendTextElement(headRow, "th", cell || "-");
  }
  thead.appendChild(headRow);
  table.appendChild(thead);
  const tbody = document.createElement("tbody");
  for (const row of rows.slice(1)) {
    const tr = document.createElement("tr");
    for (const cell of row) {
      appendTextElement(tr, "td", cell);
    }
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  wrapper.appendChild(table);
  if (note) appendTextElement(wrapper, "div", note, "preview-note");
  parent.appendChild(wrapper);
}

function flushMarkdownParagraph(parent, paragraph) {
  if (!paragraph.length) return;
  appendTextElement(parent, "p", paragraph.join(" "), "md-paragraph");
  paragraph.length = 0;
}

function isMarkdownTableRow(line) {
  const trimmed = line.trim();
  return trimmed.includes("|") && trimmed.split("|").length >= 3;
}

function isMarkdownTableSeparator(line) {
  const cells = line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
  return cells.length > 1 && cells.every((cell) => /^:?-{3,}:?$/.test(cell));
}

function parseMarkdownTableRow(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim().replace(/\*\*/g, ""));
}

function renderMarkdownTable(parent, tableLines) {
  if (tableLines.length < 3) return;
  const header = parseMarkdownTableRow(tableLines[0]);
  const body = tableLines.slice(2).map(parseMarkdownTableRow);
  const width = header.length;
  const rows = [header, ...body.map((row) => Array.from({ length: width }, (_, index) => row[index] || ""))];
  renderTableRows(parent, rows);
}

function renderMarkdownPreview(parent, content) {
  const wrapper = document.createElement("div");
  wrapper.className = "markdown-preview";
  const lines = (content || "").split(/\r?\n/);
  const paragraph = [];
  let list = null;
  let code = null;

  const closeList = () => {
    if (list) {
      wrapper.appendChild(list);
      list = null;
    }
  };
  const closeCode = () => {
    if (code) {
      wrapper.appendChild(code);
      code = null;
    }
  };

  for (let lineIndex = 0; lineIndex < lines.length; lineIndex += 1) {
    const line = lines[lineIndex];
    if (line.trim().startsWith("```")) {
      flushMarkdownParagraph(wrapper, paragraph);
      closeList();
      if (code) {
        closeCode();
      } else {
        code = document.createElement("pre");
        code.className = "md-code";
      }
      continue;
    }
    if (code) {
      code.textContent += `${line}\n`;
      continue;
    }

    if (isMarkdownTableRow(line) && isMarkdownTableSeparator(lines[lineIndex + 1] || "")) {
      flushMarkdownParagraph(wrapper, paragraph);
      closeList();
      const tableLines = [line, lines[lineIndex + 1]];
      lineIndex += 2;
      while (lineIndex < lines.length && isMarkdownTableRow(lines[lineIndex])) {
        tableLines.push(lines[lineIndex]);
        lineIndex += 1;
      }
      lineIndex -= 1;
      renderMarkdownTable(wrapper, tableLines);
      continue;
    }

    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    const bullet = line.match(/^\s*[-*]\s+(.*)$/);
    const numbered = line.match(/^\s*\d+\.\s+(.*)$/);
    if (!line.trim()) {
      flushMarkdownParagraph(wrapper, paragraph);
      closeList();
    } else if (heading) {
      flushMarkdownParagraph(wrapper, paragraph);
      closeList();
      appendTextElement(wrapper, `h${Math.min(heading[1].length + 2, 5)}`, heading[2], "md-heading");
    } else if (bullet || numbered) {
      flushMarkdownParagraph(wrapper, paragraph);
      if (!list) list = document.createElement(numbered ? "ol" : "ul");
      appendTextElement(list, "li", (bullet || numbered)[1]);
    } else {
      closeList();
      paragraph.push(line.trim());
    }
  }
  flushMarkdownParagraph(wrapper, paragraph);
  closeList();
  closeCode();
  parent.appendChild(wrapper);
}

function trimValue(id) {
  return ($(id).value || "").trim();
}

function checked(id) {
  return $(id).checked;
}

function optionalNumber(id) {
  const value = trimValue(id);
  return value ? Number(value) : "";
}

function populateCellLineOptions(cellLines) {
  const values = Array.isArray(cellLines) && cellLines.length ? cellLines : ["A549", "MCF7", "PC3"];
  const same =
    values.length === state.cellLines.length &&
    values.every((value, index) => value === state.cellLines[index]);
  if (same) return;

  state.cellLines = values;
  for (const id of ["cellId", "dataCellId"]) {
    const select = $(id);
    const current = select.value || "A549";
    select.innerHTML = "";
    for (const value of values) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = value;
      select.appendChild(option);
    }
    if (values.includes(current)) {
      select.value = current;
    } else if (values.includes("A549")) {
      select.value = "A549";
    } else {
      select.value = values[0];
    }
  }
}

function renderStatus(status) {
  const repoText = status.data_base_dir && status.data_base_dir !== status.repo_root
    ? `${status.repo_root} / data: ${status.data_base_dir}`
    : status.repo_root || "-";
  setText("repoRoot", repoText);
  setText("branchStatus", status.branch || "-");
  setText("pythonStatus", status.moagent_venv || status.python || "-");

  const envValues = Object.entries(status.env || {});
  const readyKeys = envValues.filter(([, value]) => value).map(([key]) => key.replace("_API_KEY", ""));
  const envNode = $("envStatus");
  if (readyKeys.length) {
    envNode.textContent = readyKeys.join(", ");
    envNode.className = "status-value status-good";
  } else {
    envNode.textContent = "No keys";
    envNode.className = "status-value status-warn";
  }

  const dataValues = Object.values(status.data || {});
  const readyCount = dataValues.filter(Boolean).length;
  const dataNode = $("dataStatus");
  dataNode.textContent = `${readyCount}/${dataValues.length || 0} inputs`;
  dataNode.className = `status-value ${readyCount === dataValues.length ? "status-good" : "status-warn"}`;

  const defaults = status.defaults || {};
  populateCellLineOptions(status.cell_lines || []);
  setIfEmpty("baseDir", defaults.base_dir);
  setIfEmpty("dataBaseDir", defaults.base_dir);
  setIfEmpty("dtiAssetsDir", defaults.dti_assets_dir);
  setIfEmpty("deepdtagenPython", defaults.deepdtagen_python);
  setIfEmpty("neo4jUrl", defaults.neo4j_url);
  setIfEmpty("neo4jUser", defaults.neo4j_user);

  renderJobs(status.jobs || []);
}

async function refreshStatus() {
  try {
    const status = await api("/api/status");
    renderStatus(status);
  } catch (error) {
    toast(error.message, "error");
  }
}

function renderJobs(jobs) {
  const list = $("jobList");
  list.innerHTML = "";
  setText("jobCount", jobs.length ? `${jobs.length} recent` : "No jobs");
  const silent = !state.jobStatusesInitialized;

  if (!jobs.length) {
    const empty = document.createElement("div");
    empty.className = "subtle";
    empty.textContent = "No jobs yet.";
    list.appendChild(empty);
    state.jobStatusesInitialized = true;
    return;
  }

  for (const job of jobs) {
    observeJobStatus(job, silent);
    const button = document.createElement("button");
    button.type = "button";
    button.className = `job-button ${job.id === state.activeJobId ? "active" : ""}`;
    button.addEventListener("click", () => selectJob(job.id));

    const main = document.createElement("div");
    main.className = "job-row-main";
    const title = document.createElement("span");
    title.className = "job-title";
    title.textContent = job.title || job.id;
    const status = document.createElement("span");
    status.className = `job-status ${job.status}`;
    status.textContent = job.status;
    main.append(title, status);

    const sub = document.createElement("div");
    sub.className = "job-row-sub";
    const kind = document.createElement("span");
    kind.className = "job-meta";
    kind.textContent = job.kind;
    const time = document.createElement("span");
    time.className = "job-meta";
    time.textContent = job.started_at || job.created_at || "";
    sub.append(kind, time);

    button.append(main, sub);
    list.appendChild(button);
  }
  state.jobStatusesInitialized = true;
}

function setInputMode(mode) {
  state.inputMode = mode;
  for (const button of document.querySelectorAll("[data-input-mode]")) {
    button.classList.toggle("active", button.dataset.inputMode === mode);
  }
  $("sampleFields").classList.toggle("hidden", mode !== "sample");
  $("externalFields").classList.toggle("hidden", mode !== "external");
}

function updateModelDefault() {
  if (!state.modelTouched) {
    populateModelOptions(false);
  }
}

function defaultModelFor(provider) {
  if (provider === "google") {
    return "gemini-1.5-pro";
  }
  if (provider === "bizrouter") {
    return "openai/gpt-4.1";
  }
  return "gpt-4.1";
}

function populateModelOptions(forceDefault = false) {
  const provider = trimValue("llmProvider") || "openai";
  const modelSelect = $("model");
  const current = modelSelect.value;
  const options = MODEL_OPTIONS[provider] || MODEL_OPTIONS.openai;
  const values = new Set(options);
  modelSelect.innerHTML = "";
  for (const value of options) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = value;
    modelSelect.appendChild(option);
  }
  if (!forceDefault && state.modelTouched && current && !values.has(current)) {
    const custom = document.createElement("option");
    custom.value = current;
    custom.textContent = current;
    modelSelect.appendChild(custom);
    modelSelect.value = current;
    return;
  }
  if (!forceDefault && state.modelTouched && current && values.has(current)) {
    modelSelect.value = current;
    return;
  }
  modelSelect.value = defaultModelFor(provider);
}

function updateDtiState() {
  const enabled = checked("useDti");
  const provider = trimValue("dtiProvider");
  const showBoltz = enabled && provider === "boltz";
  const showDeepDta = enabled && provider !== "bindingdb" && provider !== "boltz";
  $("dtiProvider").disabled = !enabled;
  $("boltzOptions").classList.toggle("hidden", !showBoltz);
  $("deepdtaOptions").classList.toggle("hidden", !showDeepDta);
  for (const id of ["boltzMaxTargets", "boltzDevice"]) {
    $(id).disabled = !showBoltz;
  }
  for (const id of ["dtiAssetsDir", "deepdtagenPython"]) {
    $(id).disabled = !showDeepDta;
  }
}

function updateDataFilterState() {
  const pool = trimValue("dataSearchPool");
  const enabled = pool === "filtered";
  for (const id of ["pertTime", "pertDose", "pertTimeUnit", "pertDoseUnit"]) {
    $(id).disabled = !enabled;
  }
  setText(
    "metadataFilterHint",
    enabled
      ? "Applied to the filtered runtime pool."
      : "Ignored for benchmark split and all-usable pools."
  );
}

function collectRunPayload(dryRun = false) {
  const payload = {
    dry_run: dryRun,
    cell_id: trimValue("cellId"),
    search_pool: trimValue("searchPool"),
    run_mode: "full",
    run_name: trimValue("runName"),
    log_dir: trimValue("logDir"),
    base_dir: trimValue("baseDir"),
    llm_provider: trimValue("llmProvider"),
    model: trimValue("model"),
    temperature: trimValue("temperature"),
    drug_type: trimValue("drugType"),
    exclude_genes: trimValue("excludeGenes"),
    max_replans: optionalNumber("maxReplans"),
    max_expansion_iterations: optionalNumber("maxExpansionIterations"),
    use_structure: checked("useStructure"),
    use_expression: checked("useExpression"),
    use_pathway: checked("usePathway"),
    use_tf: checked("useTf"),
    use_kg: checked("useKg"),
    use_dti: checked("useDti"),
    use_xpr: checked("useXpr"),
    use_expansion: checked("useExpansion"),
    dti_provider: trimValue("dtiProvider"),
    boltz_device: trimValue("boltzDevice"),
    boltz_max_targets: optionalNumber("boltzMaxTargets"),
    dti_assets_dir: trimValue("dtiAssetsDir"),
    deepdtagen_python: trimValue("deepdtagenPython"),
    neo4j_url: trimValue("neo4jUrl"),
    neo4j_user: trimValue("neo4jUser"),
  };

  if (state.inputMode === "sample") {
    payload.sample_id = trimValue("sampleId");
  } else {
    payload.query_id = trimValue("queryId");
    payload.smiles = trimValue("smiles");
    payload.expression_file = trimValue("expressionFile");
    payload.expression_gene_column = trimValue("expressionGeneColumn");
    payload.expression_value_column = trimValue("expressionValueColumn");
    payload.expression_format = trimValue("expressionFormat");
    payload.expression_search_method = trimValue("expressionSearchMethod");
    payload.expression_search_direction = trimValue("expressionSearchDirection");
    payload.expression_gsea_top_k = optionalNumber("expressionGseaTopK");
    payload.deseq_alpha = optionalNumber("deseqAlpha");
    payload.deseq_lfc_threshold = optionalNumber("deseqLfcThreshold");
    payload.deseq_score_column = trimValue("deseqScoreColumn");
    if (!payload.query_id) {
      throw new Error("Query ID is required for external input.");
    }
    if (!payload.smiles) {
      throw new Error("External input requires a SMILES string.");
    }
  }

  return payload;
}

async function startRun(dryRun = false) {
  try {
    const payload = collectRunPayload(dryRun);
    const job = await api("/api/runs", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    state.activeJobId = job.id;
    renderJob(job);
    await refreshStatus();
    scheduleJobPolling();
    toast(dryRun ? "Dry run started." : "MoAgent job started.");
  } catch (error) {
    toast(error.message, "error");
  }
}

function collectDataPayload() {
  return {
    dry_run: checked("dataDryRun"),
    cell_id: trimValue("dataCellId"),
    search_pool: trimValue("dataSearchPool"),
    base_dir: trimValue("dataBaseDir"),
    pert_time: trimValue("pertTime"),
    pert_dose: trimValue("pertDose"),
    pert_time_unit: trimValue("pertTimeUnit"),
    pert_dose_unit: trimValue("pertDoseUnit"),
    validate_after: checked("validateAfter"),
  };
}

async function prepareData() {
  try {
    const payload = collectDataPayload();
    const job = await api("/api/data/prepare", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    state.activeJobId = job.id;
    renderJob(job);
    await refreshStatus();
    scheduleJobPolling();
    toast(payload.dry_run ? "Data dry run started. No files will be written." : "Data preparation job started.");
  } catch (error) {
    toast(error.message, "error");
  }
}

async function uploadExpression(file) {
  if (!file) return;
  $("uploadStatus").textContent = "Uploading...";
  const reader = new FileReader();
  reader.onload = async () => {
    try {
      const payload = await api("/api/uploads/expression", {
        method: "POST",
        body: JSON.stringify({ filename: file.name, content: reader.result }),
      });
      $("expressionFile").value = payload.path;
      $("uploadStatus").textContent = `${file.name} uploaded`;
      toast("Expression file staged.");
    } catch (error) {
      $("uploadStatus").textContent = "Upload failed";
      toast(error.message, "error");
    }
  };
  reader.onerror = () => {
    $("uploadStatus").textContent = "Read failed";
    toast("Could not read the selected file.", "error");
  };
  reader.readAsText(file);
}

async function selectJob(jobId) {
  state.activeJobId = jobId;
  await refreshJob();
  await refreshStatus();
  scheduleJobPolling();
}

async function refreshJob() {
  if (!state.activeJobId) return;
  try {
    const job = await api(`/api/jobs/${state.activeJobId}`);
    renderJob(job);
    if (!["running", "queued", "stopping"].includes(job.status)) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  } catch (error) {
    toast(error.message, "error");
  }
}

function scheduleJobPolling() {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = window.setInterval(refreshJob, 1400);
}

function renderJob(job) {
  state.activeJob = job;
  observeJobStatus(job);
  setText("activeJobTitle", `${job.kind} / ${job.title || job.id}`);
  setText("consoleLog", job.log || "No log output yet.");
  const status = $("activeJobStatus");
  status.textContent = job.status || "idle";
  status.className = `run-pill ${job.status || ""}`;
  const artifactPaths = new Set((job.artifacts || []).map((artifact) => artifact.path));
  if (state.selectedArtifactPath && !artifactPaths.has(state.selectedArtifactPath)) {
    state.selectedArtifactPath = "";
  }
  $("stopJobBtn").disabled = !["running", "queued"].includes(job.status);
  $("downloadJobBtn").disabled = !job.log_dir || ["queued", "running", "stopping"].includes(job.status);
  $("downloadArtifactBtn").disabled = !state.selectedArtifactPath;
  renderArtifacts(job.artifacts || []);
  renderSummary(job.summary);
  const consoleNode = $("consoleLog");
  consoleNode.scrollTop = consoleNode.scrollHeight;
}

function renderSummary(summary) {
  const panel = $("summaryPanel");
  panel.innerHTML = "";
  if (!summary) {
    const empty = document.createElement("div");
    empty.className = "summary-empty";
    empty.textContent = "Start a MoAgent run to see a structured summary here.";
    panel.appendChild(empty);
    return;
  }

  const head = document.createElement("div");
  head.className = "summary-headline";
  const title = document.createElement("strong");
  title.textContent = summary.headline || "Run summary";
  const status = document.createElement("span");
  status.className = `summary-status ${summary.status || ""}`;
  status.textContent = summary.status || "idle";
  head.append(title, status);
  panel.appendChild(head);

  const message = document.createElement("p");
  message.className = "summary-message";
  message.textContent = summary.message || "";
  panel.appendChild(message);

  if (!summary.available) {
    return;
  }

  if (Array.isArray(summary.targets) && summary.targets.length) {
    const targets = document.createElement("div");
    targets.className = "target-summary";
    const label = document.createElement("div");
    label.className = "summary-section-label";
    label.textContent = "Ranked targets";
    targets.appendChild(label);

    for (const target of summary.targets) {
      const row = document.createElement("div");
      row.className = "target-row";
      const rank = document.createElement("span");
      rank.className = "target-rank";
      rank.textContent = `#${target.rank || ""}`;
      const body = document.createElement("div");
      body.className = "target-body";
      const name = document.createElement("strong");
      name.textContent = target.gene_symbol || "-";
      const source = document.createElement("span");
      source.className = "target-source";
      source.textContent = target.source || "MoAgent";
      const rationale = document.createElement("p");
      rationale.textContent = target.rationale || "";
      body.append(name, source, rationale);
      row.append(rank, body);
      targets.appendChild(row);
    }
    panel.appendChild(targets);
  }

  const reportItems = [
    ["Final report", summary.final_report, summary.files && summary.files.final_report],
    ["MoA narrative", summary.narrative, summary.files && summary.files.moa_narrative],
  ];
  for (const [label, content, path] of reportItems) {
    if (!content) continue;
    const details = document.createElement("details");
    details.className = "summary-details";
    details.open = label === "Final report";
    const summaryNode = document.createElement("summary");
    summaryNode.textContent = label;
    const body = document.createElement("div");
    body.className = "summary-markdown";
    renderMarkdownPreview(body, content);
    details.append(summaryNode, body);
    if (path) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "ghost-button small-button";
      button.textContent = "Preview artifact";
      button.addEventListener("click", () => previewArtifact(path));
      details.appendChild(button);
    }
    panel.appendChild(details);
  }
}

function renderArtifacts(artifacts) {
  const list = $("artifactList");
  list.innerHTML = "";
  const orderedArtifacts = [...artifacts].sort((left, right) => String(right.mtime || "").localeCompare(String(left.mtime || "")));
  if (!orderedArtifacts.length) {
    const empty = document.createElement("div");
    empty.className = "subtle";
    empty.textContent = "No artifacts yet.";
    list.appendChild(empty);
    return;
  }

  for (const artifact of orderedArtifacts) {
    const button = document.createElement("button");
    button.className = `artifact-button ${artifact.path === state.selectedArtifactPath ? "active" : ""}`;
    button.type = "button";
    button.addEventListener("click", () => previewArtifact(artifact.path));

    const name = document.createElement("span");
    name.className = "artifact-name";
    name.textContent = artifact.relative || artifact.name;
    const size = document.createElement("span");
    size.className = "artifact-size";
    size.textContent = `${formatBytes(artifact.bytes)} ${artifact.mtime || ""}`;
    button.append(name, size);
    list.appendChild(button);
  }
}

async function previewArtifact(path) {
  try {
    state.selectedArtifactPath = path;
    $("downloadArtifactBtn").disabled = false;
    const payload = await api(`/api/artifact?path=${encodeURIComponent(path)}`);
    renderArtifactPreview(payload);
    renderArtifacts(state.activeJob && state.activeJob.artifacts ? state.activeJob.artifacts : []);
  } catch (error) {
    toast(error.message, "error");
  }
}

function renderArtifactPreview(payload) {
  const node = $("artifactPreview");
  clearNode(node);
  const content = payload.content || "";
  const path = payload.path || "";

  const header = document.createElement("div");
  header.className = "preview-header";
  appendTextElement(header, "strong", basename(path) || "Artifact");
  const meta = document.createElement("span");
  meta.textContent = payload.truncated ? "Preview truncated" : "Formatted preview";
  header.appendChild(meta);
  node.appendChild(header);

  const ext = extension(path);
  if (ext === ".json") {
    renderJsonPreview(node, content);
    appendRawDetails(node, content);
  } else if (ext === ".csv" || ext === ".tsv") {
    renderTablePreview(node, content, path);
    appendRawDetails(node, content);
  } else if (ext === ".md") {
    if (looksDelimitedTable(content)) {
      renderTablePreview(node, content, path);
    } else {
      renderMarkdownPreview(node, content);
    }
    appendRawDetails(node, content);
  } else {
    const pre = document.createElement("pre");
    pre.className = "raw-preview always-open";
    pre.textContent = content;
    node.appendChild(pre);
  }
}

async function downloadBlobResponse(response, fallbackName) {
  if (!response.ok) {
    let message = `Download failed: ${response.status}`;
    try {
      const payload = await response.json();
      message = payload.error || message;
    } catch {
      // Keep the HTTP status message.
    }
    throw new Error(message);
  }
  const blob = await response.blob();
  const disposition = response.headers.get("Content-Disposition") || "";
  const match = disposition.match(/filename="([^"]+)"/);
  const filename = match ? match[1] : fallbackName;
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

async function downloadActiveJob() {
  if (!state.activeJobId) return;
  try {
    const scope = trimValue("downloadScope") || "markdown";
    const response = await fetch(`/api/jobs/${state.activeJobId}/download?scope=${encodeURIComponent(scope)}`);
    await downloadBlobResponse(response, `moagent_${state.activeJobId}_${scope}.zip`);
    toast(scope === "trajectory" ? "Trajectory archive downloaded." : "Markdown reports downloaded.");
  } catch (error) {
    toast(error.message, "error");
  }
}

async function downloadSelectedArtifact() {
  if (!state.selectedArtifactPath) return;
  try {
    const response = await fetch(`/api/artifact/download?path=${encodeURIComponent(state.selectedArtifactPath)}`);
    await downloadBlobResponse(response, basename(state.selectedArtifactPath) || "artifact");
    toast("Selected artifact downloaded.");
  } catch (error) {
    toast(error.message, "error");
  }
}

function toggleConsole() {
  state.consoleCollapsed = !state.consoleCollapsed;
  $("consoleLog").classList.toggle("hidden", state.consoleCollapsed);
  $("toggleConsoleBtn").textContent = state.consoleCollapsed ? "Show log" : "Hide log";
}

async function stopActiveJob() {
  if (!state.activeJobId) return;
  try {
    const job = await api(`/api/jobs/${state.activeJobId}/stop`, { method: "POST", body: "{}" });
    renderJob(job);
    toast("Stop signal sent.");
  } catch (error) {
    toast(error.message, "error");
  }
}

function wireEvents() {
  for (const button of document.querySelectorAll("[data-input-mode]")) {
    button.addEventListener("click", () => setInputMode(button.dataset.inputMode));
  }
  $("runForm").addEventListener("submit", (event) => {
    event.preventDefault();
    startRun(false);
  });
  $("dataForm").addEventListener("submit", (event) => {
    event.preventDefault();
    prepareData();
  });
  $("dryRunBtn").addEventListener("click", () => startRun(true));
  $("refreshStatusBtn").addEventListener("click", refreshStatus);
  $("stopJobBtn").addEventListener("click", stopActiveJob);
  $("downloadJobBtn").addEventListener("click", downloadActiveJob);
  $("downloadArtifactBtn").addEventListener("click", downloadSelectedArtifact);
  $("toggleConsoleBtn").addEventListener("click", toggleConsole);
  $("expressionUpload").addEventListener("change", (event) => uploadExpression(event.target.files[0]));
  $("llmProvider").addEventListener("change", () => {
    state.modelTouched = false;
    populateModelOptions(true);
  });
  $("model").addEventListener("change", () => {
    state.modelTouched = true;
  });
  $("useDti").addEventListener("change", updateDtiState);
  $("dtiProvider").addEventListener("change", updateDtiState);
  $("dataSearchPool").addEventListener("change", updateDataFilterState);
  $("dataCellId").addEventListener("change", () => {
    $("cellId").value = $("dataCellId").value;
  });
  $("cellId").addEventListener("change", () => {
    $("dataCellId").value = $("cellId").value;
  });
}

async function init() {
  wireEvents();
  setInputMode("sample");
  populateModelOptions(true);
  updateDtiState();
  updateDataFilterState();
  await refreshStatus();
  state.statusTimer = window.setInterval(refreshStatus, 10000);
}

document.addEventListener("DOMContentLoaded", init);
