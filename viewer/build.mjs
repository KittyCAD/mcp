import { build } from "esbuild";
import { readFile, writeFile, readdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

process.chdir(fileURLToPath(new URL(".", import.meta.url)));
const result = await build({
  entryPoints: ["app.mjs"],
  bundle: true,
  minify: true,
  write: false,
  format: "iife",
  target: "es2022",
  metafile: true,
  legalComments: "inline",
});
const packages = new Set();
for (const name of Object.keys(result.metafile.inputs)) {
  const match = name.match(/^node_modules\/((?:@[^/]+\/)?[^/]+)/);
  if (match) packages.add(match[1]);
}
const licenses = [];
for (const name of [...packages].sort()) {
  const dir = path.join("node_modules", name);
  for (const file of (await readdir(dir))
    .sort()
    .filter((f) => /^(license|notice)(\.|$)/i.test(f))) {
    licenses.push(name + "\n" + (await readFile(path.join(dir, file), "utf8")));
  }
}
const escapeHtml = (s) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;");
const html = await readFile("template.html", "utf8");
const script = result.outputFiles[0].text.replace(/<\/script/gi, "<\\/script");
const bundle =
  "<template id='licenses'>" +
  escapeHtml(licenses.join("\n")) +
  "</template>\n<script>" +
  script +
  "</script>";
await writeFile(
  "../src/zoo_mcp/assets/kcl-preview.html",
  html.replace("<!-- bundle -->", () => bundle),
);
