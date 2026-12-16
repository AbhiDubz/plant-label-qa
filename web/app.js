// Tag check: tap plants to tag them, see the checks update. The page keeps the tags;
// the server only computes.

const $ = (sel, root = document) => root.querySelector(sel);
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
};

const state = {
  crop: null, rule: "nearest", size: 600, seed: 7,
  mode: "crop",
  tags: new Map(),      // plant id -> "crop" | "weed"
  plants: [],           // plant ids in display order
  tiles: new Map(),     // plant id -> tile in the main grid
  result: null,
  showGuess: false,
};
let assessTimer = null;
let requestNo = 0;

// ---------------------------------------------------------------- server calls
async function api(path, body) {
  const res = await fetch(path, body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  } : undefined);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
  return data;
}
const payload = () => ({
  crop: state.crop, rule: state.rule, size: state.size, seed: state.seed,
  tags: Object.fromEntries(state.tags),
});
function notice(text) {
  const box = $("#notice");
  box.hidden = !text;
  box.textContent = text || "";
}

// ---------------------------------------------------------------- saved tags
const storeKey = () => `tag-check:${state.crop}:${state.size}:${state.seed}`;
function saveTags() {
  try { localStorage.setItem(storeKey(), JSON.stringify([...state.tags])); } catch { /* private mode */ }
}
function loadTags() {
  try {
    const known = new Set(state.plants);
    const saved = JSON.parse(localStorage.getItem(storeKey()) || "[]");
    return new Map(saved.filter(([id, tag]) => known.has(id) && (tag === "crop" || tag === "weed")));
  } catch { return new Map(); }
}

// ---------------------------------------------------------------- tiles
const TAG_WORD = { crop: "Crop", weed: "Weed" };

function makeTile(id, number) {
  const tile = el("button", "plant");
  tile.dataset.id = id;
  tile.dataset.number = number;
  const img = el("img");
  img.src = `/thumb/${id}.jpg`;
  img.alt = "";
  img.loading = "lazy";
  img.decoding = "async";
  img.width = img.height = 288;
  tile.append(img, el("span", "stake"), el("span", "flag", "Check"), el("span", "guess"));
  paintTile(tile);
  return tile;
}

function paintTile(tile) {
  const id = Number(tile.dataset.id);
  const tag = state.tags.get(id);
  tile.classList.toggle("is-crop", tag === "crop");
  tile.classList.toggle("is-weed", tag === "weed");
  $(".stake", tile).textContent = tag ? TAG_WORD[tag] : "";
  tile.setAttribute("aria-pressed", tag ? "true" : "false");
  tile.setAttribute("aria-label",
    `Plant ${tile.dataset.number}, ${tag ? `tagged ${tag}` : "not tagged"}`);
}

function paintEverywhere(id) {
  document.querySelectorAll(`.plant[data-id="${id}"]`).forEach(paintTile);
}

function tap(id) {
  const current = state.tags.get(id);
  if (state.mode === "erase" || current === state.mode) state.tags.delete(id);
  else state.tags.set(id, state.mode);
  paintEverywhere(id);
  if (state.tags.has(id)) {  // the label slides in to confirm the tap
    document.querySelectorAll(`.plant[data-id="${id}"]`).forEach((tile) => {
      tile.classList.remove("just-tagged");
      void tile.offsetWidth;
      tile.classList.add("just-tagged");
    });
  }
  saveTags();
  queueAssess();
}

document.addEventListener("click", (event) => {
  const tile = event.target.closest(".plant");
  if (tile) tap(Number(tile.dataset.id));
});

// ---------------------------------------------------------------- mode
function setMode(mode) {
  state.mode = mode;
  document.body.dataset.mode = mode;
  document.querySelectorAll(".mode").forEach((button) => {
    button.setAttribute("aria-checked", String(button.dataset.mode === mode));
  });
}
document.querySelectorAll(".mode").forEach((button) => {
  button.addEventListener("click", () => setMode(button.dataset.mode));
});
document.addEventListener("keydown", (event) => {
  if (event.metaKey || event.ctrlKey || event.altKey) return;
  if (event.target.closest("input, select, textarea")) return;
  const mode = { c: "crop", w: "weed", e: "erase" }[event.key.toLowerCase()];
  if (mode) setMode(mode);
});

// ---------------------------------------------------------------- field
async function loadField() {
  notice("");
  const query = new URLSearchParams({ crop: state.crop, size: state.size, seed: state.seed });
  let data;
  try { data = await api(`/api/field?${query}`); } catch (e) { return notice(serverDown(e)); }
  state.plants = data.plants;
  state.tags = loadTags();
  state.tiles.clear();
  const field = $("#field");
  const tiles = state.plants.map((id, i) => {
    const tile = makeTile(id, i + 1);
    state.tiles.set(id, tile);
    return tile;
  });
  field.replaceChildren(...tiles);
  field.parentElement.scrollTop = 0;
  await assess();
}

const serverDown = (e) => (e instanceof TypeError
  ? "Can't reach the server. Start it again, then reload this page."
  : e.message);

// ---------------------------------------------------------------- checks
function queueAssess() {
  clearTimeout(assessTimer);
  assessTimer = setTimeout(assess, 120);
}

async function assess() {
  const mine = ++requestNo;
  // Say "Checking" only if the answer is slow, so quick answers do not flicker.
  const slow = setTimeout(() => { $("#busy").hidden = false; }, 250);
  $("#panel").setAttribute("aria-busy", "true");
  let result;
  try {
    result = await api("/api/assess", payload());
  } catch (e) {
    return notice(serverDown(e));
  } finally {
    clearTimeout(slow);
    if (mine === requestNo) {
      $("#busy").hidden = true;
      $("#panel").removeAttribute("aria-busy");
    }
  }
  if (mine !== requestNo) return;  // a newer tap is already on its way
  notice("");
  state.result = result;
  renderPanel(result);
  paintChecks(result);
  if ($("#truth").open) loadTruth();
}

function paintChecks(r) {
  const flagged = new Set(r.suspicious.map((s) => s.id));
  r.lookalikes.forEach((pair) => { flagged.add(pair.crop); flagged.add(pair.weed); });
  for (const [id, tile] of state.tiles) {
    tile.classList.toggle("needs-check", flagged.has(id));
    const guess = r.predictions[id];
    tile.classList.toggle("guess-crop", guess === 1);
    tile.classList.toggle("guess-weed", guess === 0);
    $(".guess", tile).textContent = guess === 1 ? "Keep" : guess === 0 ? "Weed" : "";
  }
}

const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const thumb = (id, cls) => {
  const img = el("img", cls);
  img.src = `/thumb/${id}.jpg`;
  img.alt = "";
  img.width = img.height = 58;
  return img;
};

function showButton(id) {
  const button = el("button", "plain", "Show");
  button.addEventListener("click", () => find(id));
  return button;
}

function setSheet(open) {
  document.body.classList.toggle("sheet-open", open);
  $("#sheet-toggle").setAttribute("aria-expanded", String(open));
  // Park the sheet just above the bottom bar, whatever its height is.
  $("#panel").style.setProperty("--rail-bottom", `${$(".rail").offsetHeight}px`);
  if (open) $("#sheet-close").focus({ preventScroll: true });
}

function find(id) {
  const tile = state.tiles.get(id);
  if (!tile) return;
  setSheet(false);
  tile.scrollIntoView({ block: "center", behavior: "smooth" });
  tile.classList.add("found");
  setTimeout(() => tile.classList.remove("found"), 1800);
}

function issueRow(thumbs, text, showId) {
  const row = el("li", "issue");
  const pics = el("div", "issue-thumbs");
  pics.append(...thumbs);
  const body = el("div");
  body.append(el("p", null, text), showButton(showId));
  row.append(pics, body);
  return row;
}

function miniTiles(container, items, leanText) {
  container.replaceChildren(...items.map((item) => {
    const id = item.id ?? item;
    const tile = makeTile(id, state.plants.indexOf(id) + 1);
    if (leanText) tile.append(el("span", "lean", leanText(item)));
    return tile;
  }));
}

// One line of status: shown above the buttons on narrow screens, and read out by
// screen readers after each change.
function renderStatus(r) {
  const status = $("#status");
  const crop = el("span");
  crop.append(el("b", "s-crop", r.n_crop), " crop");
  const weed = el("span");
  weed.append(el("b", "s-weed", r.n_weed), " weed");
  let note = "Tag one of each to start";
  if (r.ready) {
    note = r.readiness === null ? "Tag 2 of each for an estimate"
      : `Balanced accuracy about ${Math.round(r.readiness * 100)}%`;
  }
  status.replaceChildren(crop, weed, el("span", "s-note", note));
  $("#live").textContent = `${plural(r.n_crop, "crop tag")}, ${plural(r.n_weed, "weed tag")}. ${note}.`;
}

function renderPanel(r) {
  renderStatus(r);
  $("#start").hidden = r.ready;
  for (const id of ["summary", "accuracy", "issues", "next", "unknown", "preview"]) {
    $(`#${id}`).hidden = true;
  }
  $("#sheet-count").textContent = "";
  if (!r.ready) {
    if (r.n_crop + r.n_weed > 0) {
      $("#summary").hidden = false;
      $("#n-crop").textContent = r.n_crop;
      $("#n-weed").textContent = r.n_weed;
      const advice = $("#advice");
      advice.hidden = false;
      advice.textContent = r.n_crop === 0 ? "Now tag a crop plant." : "Now tag a weed.";
      $("#start").hidden = true;
    }
    return;
  }

  // Tag counts and the one piece of advice that matters most.
  $("#summary").hidden = false;
  $("#n-crop").textContent = r.n_crop;
  $("#n-weed").textContent = r.n_weed;
  const mix = r.advice.find((line) => line.startsWith("You have"));
  const advice = $("#advice");
  advice.hidden = !mix;
  if (mix) {
    advice.textContent = r.n_weed > r.n_crop
      ? "Mostly weeds. Tag sets like this killed far more crop in tests. Tag more crop plants."
      : "Mostly crop. Tag more weeds, ideally one of each kind you can see.";
  }

  // Estimated balanced accuracy.
  $("#accuracy").hidden = false;
  if (r.readiness === null) {
    $("#accuracy-value").textContent = "Not yet";
    $("#accuracy-note").textContent = "Needs at least 2 crop tags and 2 weed tags.";
  } else {
    $("#accuracy-value").textContent = `${Math.round(r.readiness * 100)}%`;
    $("#accuracy-note").textContent =
      "The average of crop kept and weeds caught, so it can hide a high crop kill. " +
      "A rough guess from the tags alone: off by 5 to 9 points in tests.";
  }

  // Tags worth a second look.
  const rows = [];
  for (const pair of r.lookalikes) {
    rows.push(issueRow([thumb(pair.crop, "t-crop"), thumb(pair.weed, "t-weed")],
      "A crop tag and a weed tag look alike. Was one a mis-tap?", pair.crop));
  }
  for (const tag of r.suspicious) {
    const other = tag.tagged === "crop" ? "weed" : "crop";
    rows.push(issueRow([thumb(tag.id, `t-${tag.tagged}`)],
      `Tagged ${tag.tagged}, but your other tags would call it ${other}.`, tag.id));
  }
  // This section stays in place when it is empty, so the panel below it does not jump.
  $("#issues").hidden = false;
  $("#issues-none").hidden = rows.length > 0;
  $("#issues-title").textContent = rows.length === 1 ? "Check this tag" : "Check these tags";
  $("#issue-list").replaceChildren(...rows);
  $("#sheet-count").textContent = rows.length ? String(rows.length) : "";

  // Suggestions.
  $("#next").hidden = r.suggestions.length === 0;
  miniTiles($("#next-grid"), r.suggestions, (s) => `leans ${s.leans}`);

  // Plants unlike every tag.
  $("#unknown").hidden = r.unknown.count === 0;
  if (r.unknown.count) {
    $("#unknown-note").textContent =
      `${plural(r.unknown.count, "plant")} look unlike every tag. Maybe a weed you have not ` +
      "tagged. This check is unreliable: it finds a group almost every time.";
    miniTiles($("#unknown-grid"), r.unknown.plants);
  }

  // What the machine would do.
  $("#preview").hidden = false;
  $("#preview-note").textContent =
    `It would keep ${plural(r.predicted_crop, "plant")} as crop and treat ` +
    `${plural(r.predicted_weed, "plant")} as weeds.`;
}

$("#preview-toggle").addEventListener("change", (event) => {
  state.showGuess = event.target.checked;
  document.body.classList.toggle("show-guess", state.showGuess);
});

// ---------------------------------------------------------------- answer key
const percent = (x) => `${(x * 100).toFixed(1)}%`;

async function loadTruth() {
  const body = $("#truth-body");
  let t;
  try { t = await api("/api/truth", payload()); } catch (e) { return notice(serverDown(e)); }
  if (!t.ready) {
    body.replaceChildren(el("p", "quiet", "Tag one crop plant and one weed first."));
    return;
  }
  const key = el("div", "key");
  const kill = el("p");
  kill.append(el("b", null, percent(t.crop_kill)), "crop killed");
  const miss = el("p");
  miss.append(el("b", null, percent(t.weed_miss)), "weeds missed");
  key.append(kill, miss);

  const sentence = el("p", "quiet",
    `${t.crop_killed} of ${plural(t.crop_total, "untagged crop plant")} would be treated as ` +
    `weed, and ${t.weeds_missed} of ${plural(t.weed_total, "untagged weed")} would be left ` +
    "standing. Only a labelled dataset can show this; a real field has no answer key.");

  const table = el("table", "species");
  const head = el("tr");
  head.append(el("th", null, "Species"), el("th", "num", "Plants"),
    el("th", "bar-cell", "Kept as crop"), el("th", "num", ""), el("th", "num", "Tags"));
  table.append(head);
  for (const row of t.species) {
    const tr = el("tr", row.is_crop ? "the-crop" : "");
    const barCell = el("td", "bar-cell");
    const bar = el("span", "bar");
    bar.style.width = `${Math.round(row.share_as_crop * 100)}%`;
    barCell.append(bar);
    tr.append(el("td", null, row.is_crop ? `${row.species} (crop)` : row.species),
      el("td", "num", row.plants), barCell,
      el("td", "num", `${Math.round(row.share_as_crop * 100)}%`), el("td", "num", row.tags));
    table.append(tr);
  }
  body.replaceChildren(key, sentence, table);
}
$("#truth").addEventListener("toggle", (event) => { if (event.target.open) loadTruth(); });

// ---------------------------------------------------------------- settings
function fieldChanged() {
  state.crop = $("#crop").value;
  state.rule = $("#rule").value;
  state.size = Number($("#size").value);
  state.seed = Math.min(9999, Math.max(0, Number($("#seed").value) || 0));
  $("#seed").value = state.seed;
  try {
    localStorage.setItem("tag-check:settings", JSON.stringify({
      crop: state.crop, rule: state.rule, size: state.size, seed: state.seed,
    }));
  } catch { /* private mode */ }
}
$("#crop").addEventListener("change", () => { fieldChanged(); loadField(); });
$("#size").addEventListener("change", () => { fieldChanged(); loadField(); });
$("#seed").addEventListener("change", () => { fieldChanged(); loadField(); });
$("#rule").addEventListener("change", () => { fieldChanged(); assess(); });
$("#clear").addEventListener("click", () => {
  const ids = [...state.tags.keys()];
  state.tags.clear();
  ids.forEach(paintEverywhere);
  saveTags();
  assess();
});
$("#sheet-toggle").addEventListener("click", () => {
  setSheet(!document.body.classList.contains("sheet-open"));
});
$("#sheet-close").addEventListener("click", () => { setSheet(false); $("#sheet-toggle").focus(); });
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && document.body.classList.contains("sheet-open")) {
    setSheet(false);
    $("#sheet-toggle").focus();
  }
});

// ---------------------------------------------------------------- start
async function start() {
  let options;
  try { options = await api("/api/options"); } catch (e) { return notice(serverDown(e)); }
  $("#crop").replaceChildren(...options.crops.map((c) => new Option(c, c)));
  $("#size").replaceChildren(...options.sizes.map((n, i) =>
    new Option(i === options.sizes.length - 1 ? `All ${n}` : String(n), n)));
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem("tag-check:settings") || "{}"); } catch { /* ignore */ }
  $("#crop").value = options.crops.includes(saved.crop) ? saved.crop : options.crops[0];
  $("#rule").value = options.rules.includes(saved.rule) ? saved.rule : "nearest";
  $("#size").value = options.sizes.includes(saved.size) ? saved.size : 600;
  $("#seed").value = Number.isInteger(saved.seed) ? saved.seed : 7;
  fieldChanged();
  await loadField();
}
start();
