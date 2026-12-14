import assert from "node:assert/strict";
import test from "node:test";
import { zipSync, strToU8 } from "fflate";
import {
  readZip,
  defaultEntry,
  previewArgs,
  readSelection,
} from "./project.mjs";

test("folder and ZIP preserve paths, config, and transitive imports", async () => {
  const files = {
    "main.kcl": 'import a from "lib/main.kcl"',
    "lib/main.kcl": 'export import a from "b.kcl"',
    "lib/b.kcl": "export a = 1",
    "project.toml": "",
  };
  const zip = Object.fromEntries(
    Object.entries(files).map(([name, text]) => [name, strToU8(text)]),
  );
  zip["notes.txt"] = strToU8("private");
  zip[".private/module.kcl"] = strToU8("private");
  assert.deepEqual({ ...readZip(zipSync(zip)) }, files);
  const selection = Object.entries(zip).map(([name, bytes]) => ({
    name,
    webkitRelativePath: "Demo/" + name,
    size: bytes.length,
    arrayBuffer: async () => bytes,
  }));
  assert.deepEqual({ ...(await readSelection(selection)) }, files);
  assert.equal(defaultEntry(Object.keys(files)), "main.kcl");
  assert.equal(
    defaultEntry(["demo/main.kcl", "demo/lib.kcl"]),
    "demo/main.kcl",
  );
  assert.equal(defaultEntry(["one.kcl", "two.kcl"]), "");
});

test("bound expanded ZIP contents and escaped tool arguments", () => {
  const zip = zipSync({ "main.kcl": new Uint8Array(524289) });
  assert.throws(() => readZip(zip), /limit|KiB/);
  assert.throws(
    () => previewArgs({ "main.kcl": "\u0002".repeat(200000) }, "main.kcl"),
    /request limit/,
  );
});
