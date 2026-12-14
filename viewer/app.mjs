import { App } from "@modelcontextprotocol/ext-apps";
import { createScene } from "./scene.mjs";
import { defaultEntry, previewArgs, readSelection } from "./project.mjs";

const app = new App({ name: "Zoo KCL viewer", version: "1.0.0" }, {});
const el = (id) => document.getElementById(id);
let scene,
  project,
  revision = 0,
  fallback,
  connected = false;

function reset() {
  revision++;
  scene?.clear();
  fallback = null;
  el("snapshot").removeAttribute("src");
  for (const id of ["camera", "canvas", "snapshot"]) el(id).hidden = true;
  el("empty").hidden = false;
  el("empty").textContent = "";
  return revision;
}
function clearSelection() {
  project = undefined;
  el("selection").hidden = true;
  el("entry").replaceChildren();
}
function showFallback(message) {
  el("canvas").hidden = el("camera").hidden = true;
  if (fallback) {
    el("snapshot").src =
      "data:" + fallback.mimeType + ";base64," + fallback.data;
    el("snapshot").hidden = false;
    el("empty").hidden = true;
    el("status").textContent = message + " Showing the isometric snapshot.";
  } else {
    el("empty").textContent = "No interactive model";
    el("empty").hidden = false;
    el("status").textContent = message;
  }
}
async function display(result) {
  const ticket = reset();
  const message =
    result.content?.find((item) => item.type === "text")?.text ??
    "Preview unavailable.";
  fallback = result.content?.find(
    (item) =>
      item.type === "image" &&
      ["image/png", "image/jpeg"].includes(item.mimeType),
  );
  if (result.isError || !result._meta?.glb) {
    if (result.isError || fallback) showFallback(message);
    else {
      el("empty").textContent = message;
      el("status").textContent = "Ready";
    }
    return;
  }
  try {
    el("canvas").hidden = false;
    scene ??= createScene(el("canvas"));
    await scene.load(result._meta.glb);
    if (ticket !== revision) return;
    el("empty").hidden = true;
    el("camera").hidden = false;
    el("status").textContent = "Drag to orbit · Shift-drag to pan";
  } catch {
    if (ticket === revision) showFallback("Interactive 3D is unavailable.");
  }
}
el("canvas").addEventListener("webglcontextlost", (event) => {
  event.preventDefault();
  revision++;
  scene?.dispose();
  scene = undefined;
  showFallback("The 3D graphics context was lost.");
});
async function choose(files) {
  if (!files.length) return;
  const ticket = reset();
  clearSelection();
  el("status").textContent = "Reading project…";
  try {
    const selected = await readSelection(files);
    if (ticket !== revision) return;
    const entries = Object.keys(selected)
      .filter((name) => name.endsWith(".kcl"))
      .sort();
    if (!entries.length)
      throw Error("Select a project containing a .kcl file.");
    project = selected;
    el("entry").add(new Option("Choose an entrypoint", ""));
    for (const entry of entries) el("entry").add(new Option(entry, entry));
    el("entry").value = defaultEntry(entries);
    el("selection").hidden = false;
    el("preview").disabled = !el("entry").value;
    el("status").textContent =
      entries.length === 1
        ? "1 KCL file selected"
        : entries.length + " KCL files selected";
  } catch (error) {
    if (ticket === revision) showFallback(error.message);
  }
}
for (const [button, input] of [
  ["open", "fileInput"],
  ["folder", "folderInput"],
]) {
  el(button).onclick = () => el(input).click();
  el(input).onchange = () => {
    void choose(Array.from(el(input).files));
    el(input).value = "";
  };
}
el("entry").onchange = () => {
  reset();
  el("preview").disabled = !el("entry").value;
  el("status").textContent = "Choose Preview in Zoo to render this entrypoint.";
};
el("preview").onclick = async () => {
  if (!connected || !project) return;
  const ticket = reset();
  el("preview").disabled = true;
  el("status").textContent = "Rendering " + el("entry").value + "…";
  try {
    const args = previewArgs(project, el("entry").value);
    const result = await app.callServerTool(
      { name: "preview_kcl", arguments: args },
      { timeout: 310000 },
    );
    if (ticket !== revision) return;
    el("preview").disabled = false;
    await display(result);
  } catch (error) {
    if (ticket === revision) {
      el("preview").disabled = false;
      showFallback(error.message);
    }
  }
};
el("fit").onclick = () => scene.fit();
el("out").onclick = () => scene.zoom(1.25);
el("in").onclick = () => scene.zoom(0.8);
el("left").onclick = () => scene.orbit(-Math.PI / 12);
el("right").onclick = () => scene.orbit(Math.PI / 12);
function hostStyle(context = {}) {
  if (context.theme) document.documentElement.style.colorScheme = context.theme;
  const fullscreen = context.displayMode === "fullscreen";
  document.documentElement.dataset.mode = context.displayMode ?? "inline";
  el("expand").hidden = !context.availableDisplayModes?.includes("fullscreen");
  el("expand").textContent = fullscreen ? "Collapse" : "Expand";
}
el("expand").onclick = async () => {
  const mode =
    document.documentElement.dataset.mode === "fullscreen"
      ? "inline"
      : "fullscreen";
  try {
    await app.requestDisplayMode({ mode });
  } catch {
    el("status").textContent = "This host could not change display mode.";
  }
};
app.onhostcontextchanged = () => hostStyle(app.getHostContext());
app.ontoolinput = () => {
  reset();
  clearSelection();
  el("status").textContent = "Preparing preview…";
};
app.ontoolresult = (result) => {
  clearSelection();
  void display(result);
};
app.ontoolcancelled = () => {
  reset();
  clearSelection();
  showFallback("Preview cancelled.");
};
app.onteardown = async () => {
  revision++;
  scene?.dispose();
  return {};
};
app
  .connect()
  .then(() => {
    connected = true;
    hostStyle(app.getHostContext());
    if (app.getHostCapabilities()?.serverTools) {
      el("open").disabled = false;
      el("folder").disabled = !("webkitdirectory" in el("folderInput"));
    } else {
      el("hint").textContent =
        "Ask the assistant to preview your KCL in this host.";
    }
  })
  .catch(() => {
    el("status").textContent = "Open this viewer from the Zoo connector.";
  });
