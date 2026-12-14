import { Unzip, UnzipInflate } from "fflate";

const MAX_BYTES = 512 * 1024;
const MAX_FILES = 128;
const decoder = new TextDecoder("utf-8", { fatal: true });
const encoder = new TextEncoder();

function sourcePath(path) {
  const parts = path.split("/");
  if (parts.some((part) => part.startsWith(".") || part === "__MACOSX"))
    return false;
  return path.endsWith(".kcl") || parts.at(-1) === "project.toml";
}

function projectBuilder() {
  const files = Object.create(null);
  let used = 0;
  function reserve(size) {
    used += size;
    if (used > MAX_BYTES)
      throw Error("Choose a project with up to 512 KiB of KCL source.");
  }
  return {
    files,
    reserve,
    add(path, chunks) {
      if (Object.hasOwn(files, path))
        throw Error("Duplicate project path: " + path);
      if (Object.keys(files).length >= MAX_FILES)
        throw Error("Choose up to 128 project files.");
      reserve(encoder.encode(path).length);
      const size = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
      const combined = new Uint8Array(size);
      let offset = 0;
      for (const chunk of chunks) {
        combined.set(chunk, offset);
        offset += chunk.length;
      }
      files[path] = decoder.decode(combined);
    },
  };
}

export function readZip(bytes) {
  if (bytes.length > 4 * 1024 * 1024) throw Error("Choose a ZIP under 4 MiB.");
  const project = projectBuilder();
  let entries = 0;
  const reader = new Unzip((file) => {
    if (++entries > 4096) throw Error("The ZIP contains too many entries.");
    if (!sourcePath(file.name)) return;
    if (file.originalSize > MAX_BYTES)
      throw Error("A ZIP entry exceeds the source limit.");
    const chunks = [];
    file.ondata = (error, chunk, final) => {
      if (error) throw error;
      project.reserve(chunk.length);
      chunks.push(chunk);
      if (final) project.add(file.name, chunks);
    };
    file.start();
  });
  reader.register(UnzipInflate);
  // Bound inflated output per push even for a misleading ZIP size header.
  for (let i = 0; i < bytes.length; i += 512) {
    reader.push(bytes.subarray(i, i + 512), i + 512 >= bytes.length);
  }
  return project.files;
}

export async function readSelection(selection) {
  const files = Array.from(selection);
  if (
    files.length === 1 &&
    !files[0].webkitRelativePath &&
    /\.zip$/i.test(files[0].name)
  ) {
    if (files[0].size > 4 * 1024 * 1024)
      throw Error("Choose a ZIP under 4 MiB.");
    return readZip(new Uint8Array(await files[0].arrayBuffer()));
  }
  const project = projectBuilder();
  for (const file of files) {
    const path = file.webkitRelativePath
      ? file.webkitRelativePath.split("/").slice(1).join("/")
      : file.name;
    if (!sourcePath(path)) continue;
    project.reserve(file.size);
    project.add(path, [new Uint8Array(await file.arrayBuffer())]);
  }
  return project.files;
}

export function defaultEntry(paths) {
  if (paths.includes("main.kcl")) return "main.kcl";
  const mains = paths.filter((path) => path.endsWith("/main.kcl"));
  if (mains.length === 1) return mains[0];
  return paths.length === 1 ? paths[0] : "";
}

export function previewArgs(files, entrypoint) {
  const args = { project_files: files, entrypoint };
  // Leave headroom for the JSON-RPC envelope in the gateway's 1 MiB request.
  if (encoder.encode(JSON.stringify(args)).length > 960 * 1024) {
    throw Error("The encoded project exceeds the hosted request limit.");
  }
  return args;
}
