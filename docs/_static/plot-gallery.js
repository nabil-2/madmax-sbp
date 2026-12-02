/* Browse saved notebook outputs. No analysis or plotting runs in the browser. */
(() => {
  "use strict";
  const root = document.getElementById("plot-gallery");
  if (!root) return;
  const staticRoot = new URL(
    "_static/plot_gallery/", new URL(document.documentElement.dataset.content_root || "../", document.baseURI)
  );
  const state = { config: null, selected: [], visible: [], open: null };
  let configurations, plotById;

  function node(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (text !== undefined) el.textContent = text;
    return el;
  }
  function button(text, action, id) {
    const el = node("button", "pg-button", text);
    el.type = "button";
    el.dataset.action = action;
    if (id) el.dataset.plot = id;
    return el;
  }
  const imageUrl = plot => new URL(plot.image, staticRoot).href;
  const selectedPlots = () => state.selected.map(id => plotById.get(id));
  function notify(message, error = false) {
    root.querySelectorAll(".pg-status").forEach(el => {
      el.textContent = message;
      el.classList.toggle("pg-error", error);
    });
  }
  function saveState() {
    const params = new URLSearchParams();
    params.set("config", state.config.id);
    if (state.selected.length) params.set("compare", state.selected.join(","));
    if (section.value) params.set("section", section.value);
    if (search.value) params.set("search", search.value);
    history.replaceState(null, "", "#" + params.toString());
  }

  root.innerHTML = `
    <div class="pg-controls" aria-label="Configuration">
      <label class="pg-collection">Collection<select id="pg-collection"></select></label>
      <label>Scale<select id="pg-scale"></select></label>
      <label>Time gate<select id="pg-gate"></select></label>
      <label>Geometry<select id="pg-geometry"></select></label>
    </div>
    <div class="pg-source"><strong id="pg-config-label"></strong><a id="pg-notebook" target="_blank" rel="noopener">Notebook ↗</a></div>
    <p class="pg-status" role="status" aria-live="polite"></p>
    <section class="pg-comparison" aria-labelledby="pg-comparison-title">
      <div class="pg-section-heading">
        <h2 id="pg-comparison-title">Comparison <span id="pg-count">0 / 4</span></h2>
        <div class="pg-actions">
          <button type="button" class="pg-button" data-action="expand-comparison">Expand comparison</button>
          <button type="button" class="pg-button" data-action="copy-comparison">Copy comparison</button>
          <button type="button" class="pg-button" data-action="download-comparison">Download</button>
          <button type="button" class="pg-button" data-action="clear">Clear</button>
        </div>
      </div>
      <div id="pg-comparison-grid" class="pg-compare-grid"></div>
    </section>
    <div class="pg-filters">
      <label>Section<select id="pg-section"></select></label>
      <label class="pg-search">Find a plot<input id="pg-search" type="search" placeholder="Boost, geometry, time gate…"></label>
      <span id="pg-result-count" aria-live="polite"></span>
    </div>
    <div id="pg-grid" class="pg-grid"></div>
    <button type="button" class="pg-button pg-floating-compare" data-action="expand-comparison" hidden>Compare selected plots</button>
    <dialog class="pg-dialog" id="pg-viewer" aria-labelledby="pg-viewer-title">
      <div class="pg-dialog-heading"><h2 id="pg-viewer-title"></h2><button type="button" class="pg-button" data-action="close-viewer">Close</button></div>
      <p id="pg-viewer-source" class="pg-muted"></p>
      <img id="pg-viewer-image" alt="">
      <p id="pg-viewer-caption" class="pg-caption"></p>
      <div class="pg-actions" id="pg-viewer-actions"></div>
      <p class="pg-status" role="status" aria-live="polite"></p>
    </dialog>
    <dialog class="pg-dialog pg-compare-dialog" id="pg-compare-dialog" aria-labelledby="pg-expanded-title">
      <div class="pg-dialog-heading"><h2 id="pg-expanded-title">Compare plots</h2><button type="button" class="pg-button" data-action="close-comparison">Close</button></div>
      <div class="pg-actions">
        <button type="button" class="pg-button" data-action="copy-comparison">Copy comparison as image</button>
        <button type="button" class="pg-button" data-action="download-comparison">Download comparison</button>
      </div>
      <p class="pg-status" role="status" aria-live="polite"></p>
      <div id="pg-expanded-grid" class="pg-compare-grid"></div>
    </dialog>`;

  const collection = root.querySelector("#pg-collection");
  const scale = root.querySelector("#pg-scale");
  const gate = root.querySelector("#pg-gate");
  const geometry = root.querySelector("#pg-geometry");
  const section = root.querySelector("#pg-section");
  const search = root.querySelector("#pg-search");
  const viewer = root.querySelector("#pg-viewer");
  const comparisonDialog = root.querySelector("#pg-compare-dialog");
  function options(select, choices, current) {
    select.replaceChildren(...choices.map(([value, label]) => {
      const option = node("option", "", label);
      option.value = value;
      return option;
    }));
    if ([...select.options].some(o => o.value === String(current))) select.value = String(current);
    select.disabled = choices.length < 2;
  }
  function setConfiguration(config, keepFilters = false) {
    state.config = config;
    collection.value = config.collection;
    const available = configurations.filter(c => c.collection === config.collection);
    for (const [select, key, names] of [
      [scale, "scale", { during: "During geometry", after: "After geometry", both: "Both policies", null: "—" }],
      [gate, "gate", { true: "On", false: "Off", null: "—" }],
      [geometry, "geometry", { var: "var | fit disks and threads", tFix: "tFix | fit disks", dFix: "dFix | fit threads", seq: "seq | fit threads, then disks", null: "—" }],
    ]) {
      options(select, [...new Set(available.map(c => String(c[key])))].map(value => [value, names[value]]), config[key]);
    }
    root.querySelector("#pg-config-label").textContent = config.label;
    root.querySelector("#pg-notebook").href = "https://github.com/nabil-2/madmax-sbp/blob/main/" + config.notebook;
    const oldSection = keepFilters ? section.value : "";
    options(section, [["", "All sections"], ...new Set(config.plots.map(p => p.section))].map(
      value => Array.isArray(value) ? value : [value, value]), oldSection);
    renderGallery();
    saveState();
  }
  function renderGallery() {
    const query = search.value.trim().toLowerCase();
    state.visible = state.config.plots.filter(p => (!section.value || p.section === section.value)
      && `${p.title} ${p.section} ${p.caption} ${p.functions}`.toLowerCase().includes(query));
    root.querySelector("#pg-result-count").textContent = `${state.visible.length} / ${state.config.plots.length} plots`;
    const grid = root.querySelector("#pg-grid");
    grid.replaceChildren();
    for (const plot of state.visible) {
      const card = node("article", "pg-card");
      card.append(node("p", "pg-eyebrow", plot.section), node("h3", "", plot.title));
      const open = button("", "open", plot.id);
      open.className = "pg-thumbnail";
      open.setAttribute("aria-label", "Open " + plot.title);
      const img = node("img");
      img.src = imageUrl(plot);
      img.alt = plot.title;
      img.loading = "lazy";
      img.decoding = "async";
      open.append(img);
      card.append(open);
      const actions = node("div", "pg-actions");
      actions.append(button("Add to comparison", "toggle", plot.id),
        button("Copy image", "copy", plot.id), downloadLink(plot));
      card.append(actions);
      grid.append(card);
    }
    if (!state.visible.length) grid.append(node("p", "pg-empty", "No plots match. Try another section or search."));
    syncButtons();
  }
  function downloadLink(plot) {
    const link = node("a", "pg-button", "Download PNG");
    link.href = imageUrl(plot);
    link.download = plot.config.id + "_" + plot.title.replace(/[^a-zA-Z0-9]+/g, "_") + ".png";
    return link;
  }
  function comparisonCard(plot) {
    const card = node("article", "pg-card pg-comparison-card");
    card.append(node("p", "pg-eyebrow", plot.config.label), node("h3", "", plot.title));
    const open = button("", "open", plot.id);
    open.className = "pg-thumbnail pg-comparison-image";
    open.setAttribute("aria-label", "Open " + plot.title + " | " + plot.config.label);
    const img = node("img");
    img.src = imageUrl(plot);
    img.alt = plot.title + " | " + plot.config.label;
    open.append(img);
    const actions = node("div", "pg-actions");
    actions.append(button("Remove", "toggle", plot.id), button("Copy image", "copy", plot.id), downloadLink(plot));
    card.append(open, actions);
    return card;
  }
  function renderComparison() {
    const plots = selectedPlots();
    for (const id of ["#pg-comparison-grid", "#pg-expanded-grid"]) {
      const grid = root.querySelector(id);
      grid.replaceChildren(...plots.map(comparisonCard));
      grid.classList.toggle("pg-single", plots.length === 1);
      if (!plots.length) grid.append(node("p", "pg-empty", "Add up to four plots. Your selection stays here when you change configuration."));
    }
    root.querySelector("#pg-count").textContent = `${plots.length} / 4`;
    const floating = root.querySelector(".pg-floating-compare");
    floating.hidden = !plots.length;
    floating.textContent = `Compare ${plots.length} / 4 plots`;
    root.querySelectorAll('[data-action$="comparison"], [data-action="clear"]').forEach(b => {
      if (b.dataset.action !== "close-comparison") b.disabled = !plots.length;
    });
    syncButtons();
  }
  function syncButtons() {
    root.querySelectorAll('[data-action="toggle"]').forEach(b => {
      const chosen = state.selected.includes(b.dataset.plot);
      b.setAttribute("aria-pressed", String(chosen));
      b.textContent = chosen ? "Remove from comparison" : "Add to comparison";
      b.classList.toggle("pg-selected", chosen);
    });
  }
  function togglePlot(id) {
    const index = state.selected.indexOf(id);
    if (index >= 0) state.selected.splice(index, 1);
    else if (state.selected.length < 4) state.selected.push(id);
    else {
      notify("Four plots are already selected. Remove one to add another.", true);
      return;
    }
    renderComparison();
    saveState();
    notify(`${state.selected.length} of 4 comparison slots selected.`);
  }
  function openPlot(id) {
    const plot = plotById.get(id);
    state.open = id;
    root.querySelector("#pg-viewer-title").textContent = plot.title;
    root.querySelector("#pg-viewer-source").textContent = plot.config.label;
    const image = root.querySelector("#pg-viewer-image");
    image.src = imageUrl(plot);
    image.alt = plot.title + " | " + plot.config.label;
    root.querySelector("#pg-viewer-caption").textContent = plot.caption;
    const actions = root.querySelector("#pg-viewer-actions");
    const index = state.visible.findIndex(p => p.id === id);
    const previous = button("Previous", "previous");
    const next = button("Next", "next");
    previous.disabled = index <= 0;
    next.disabled = index < 0 || index === state.visible.length - 1;
    actions.replaceChildren(previous, next, button("Add to comparison", "toggle", id),
      button("Copy image", "copy", id), downloadLink(plot));
    syncButtons();
    if (!viewer.open) viewer.showModal();
  }
  function movePlot(direction) {
    const index = state.visible.findIndex(p => p.id === state.open);
    if (index >= 0 && state.visible[index + direction]) openPlot(state.visible[index + direction].id);
  }
  async function imageBlob(plot) {
    const response = await fetch(imageUrl(plot));
    if (!response.ok) throw new Error("Could not load this plot.");
    return new Blob([await response.blob()], { type: "image/png" });
  }
  async function copyImage(blobPromise, control) {
    try {
      if (!window.isSecureContext || !navigator.clipboard?.write || !window.ClipboardItem) {
        throw new Error("Copying images needs HTTPS or localhost and a browser with image clipboard support. Download PNG is also available.");
      }
      // Start clipboard.write in the click handler. A Blob promise preserves the
      // user gesture while the original PNG (or comparison canvas) is loaded.
      await navigator.clipboard.write([new ClipboardItem({ "image/png": blobPromise })]);
      notify("PNG image copied to clipboard.");
      const label = control.textContent;
      control.textContent = "Copied!";
      setTimeout(() => { if (control.isConnected) control.textContent = label; }, 1600);
    } catch (error) {
      // Consume a rejected image promise as well as the clipboard rejection.
      blobPromise.catch(() => {});
      notify(error.message + " If clipboard permission is blocked, use Download PNG.", true);
    }
  }
  async function comparisonBlob() {
    const plots = selectedPlots(); // Snapshot the selection for this copy.
    const images = await Promise.all(plots.map(async plot => {
      const img = new Image();
      img.src = imageUrl(plot);
      await img.decode();
      return img;
    }));
    if (!images.length) throw new Error("Select a plot first.");
    const columns = Math.min(2, images.length), gap = 24, header = 110;
    const width = Math.min(1800, Math.max(900, ...images.map(i => i.naturalWidth)));
    const rowHeights = [];
    for (let i = 0; i < images.length; i += columns) {
      rowHeights.push(Math.ceil(Math.max(...images.slice(i, i + columns).map(img =>
        img.naturalHeight * width / img.naturalWidth))) + header + gap);
    }
    const canvas = document.createElement("canvas");
    canvas.width = columns * width + (columns + 1) * gap;
    canvas.height = rowHeights.reduce((a, b) => a + b, gap);
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    function textLines(text, x, y, font, lineHeight) {
      ctx.font = font;
      let line = "", count = 0;
      for (const word of text.split(/\s+/)) {
        const next = line ? line + " " + word : word;
        if (ctx.measureText(next).width > width - 20 && line) {
          ctx.fillText(line, x, y + count * lineHeight);
          count += 1;
          if (count === 2) return;
          line = word;
        } else line = next;
      }
      if (line) ctx.fillText(line, x, y + count * lineHeight);
    }
    let y = gap;
    images.forEach((img, index) => {
      const row = Math.floor(index / columns), x = gap + (index % columns) * (width + gap);
      if (index && index % columns === 0) y += rowHeights[row - 1];
      ctx.fillStyle = "#334155";
      textLines(plots[index].config.label, x, y + 24, "20px sans-serif", 25);
      ctx.fillStyle = "#102638";
      textLines(plots[index].title, x, y + 76, "bold 22px sans-serif", 26);
      const height = img.naturalHeight * width / img.naturalWidth;
      ctx.drawImage(img, x, y + header, width, height);
    });
    return new Promise((resolve, reject) => canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error("Could not create the comparison image.")), "image/png"));
  }
  async function downloadComparison() {
    try {
      const url = URL.createObjectURL(await comparisonBlob());
      const link = document.createElement("a");
      link.href = url;
      link.download = "madmax-sbp-comparison.png";
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 30000);
    } catch (error) { notify(error.message, true); }
  }

  root.addEventListener("click", event => {
    const control = event.target.closest("[data-action]");
    if (!control || control.disabled) return;
    const id = control.dataset.plot;
    switch (control.dataset.action) {
      case "open": openPlot(id); break;
      case "toggle": togglePlot(id); break;
      case "copy": void copyImage(imageBlob(plotById.get(id)), control); break;
      case "clear": state.selected = []; renderComparison(); saveState(); notify("Comparison cleared."); break;
      case "expand-comparison": comparisonDialog.showModal(); break;
      case "close-comparison": comparisonDialog.close(); break;
      case "close-viewer": viewer.close(); break;
      case "copy-comparison": void copyImage(comparisonBlob(), control); break;
      case "download-comparison": void downloadComparison(); break;
      case "previous": movePlot(-1); break;
      case "next": movePlot(1); break;
    }
  });
  viewer.addEventListener("keydown", event => {
    if (event.key === "ArrowLeft") movePlot(-1);
    if (event.key === "ArrowRight") movePlot(1);
  });
  collection.addEventListener("change", () => {
    const available = configurations.filter(c => c.collection === collection.value);
    setConfiguration(available.find(c => String(c.scale) === scale.value && String(c.gate) === gate.value && String(c.geometry) === geometry.value) || available[0]);
  });
  for (const select of [scale, gate, geometry]) select.addEventListener("change", () => {
    const config = configurations.find(c => c.collection === collection.value
      && String(c.scale) === scale.value && String(c.gate) === gate.value && String(c.geometry) === geometry.value);
    if (config) setConfiguration(config, true);
  });
  section.addEventListener("change", () => { renderGallery(); saveState(); });
  search.addEventListener("input", () => { renderGallery(); saveState(); });

  fetch(new URL("manifest.json", staticRoot), { cache: "no-cache" }).then(response => {
    if (!response.ok) throw new Error("The gallery image index could not be loaded.");
    return response.json();
  }).then(manifest => {
    configurations = manifest.configurations;
    plotById = new Map();
    configurations.forEach(config => config.plots.forEach(plot => {
      plot.config = config;
      plotById.set(plot.id, plot);
    }));
    options(collection, manifest.collections.map(c => [c.id, c.label]));
    const params = new URLSearchParams(location.hash.slice(1));
    const currentId = id => (id || "").replace(/_tVar(?=_|$|:|-)/g, "_var");
    state.selected = [...new Set((params.get("compare") || "").split(",").map(currentId))].filter(id => plotById.has(id)).slice(0, 4);
    search.value = params.get("search") || "";
    const config = configurations.find(c => c.id === currentId(params.get("config"))) || configurations[0];
    setConfiguration(config);
    if ([...section.options].some(o => o.value === params.get("section"))) section.value = params.get("section");
    renderGallery();
    renderComparison();
    saveState();
    root.setAttribute("aria-busy", "false");
  }).catch(error => {
    root.setAttribute("aria-busy", "false");
    notify(error.message + " Rebuild the documentation or open this page through the documentation server.", true);
  });
})();
