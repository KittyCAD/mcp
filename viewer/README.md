# KCL preview

Ask Zoo to preview the KCL it generated. For a local model, ask Zoo to open the KCL viewer, select a file, project folder, or ZIP, choose the entrypoint, and click **Preview in Zoo**. Orbit by dragging, pan with Shift-drag or the arrow keys on the focused canvas, and zoom using the wheel or buttons.

Project folders and ZIPs preserve relative paths for KCL imports. The picker sends UTF-8 `.kcl` sources and `project.toml` to the authenticated Zoo engine. Hidden files and other formats are excluded. Projects that import external CAD assets need the standalone Zoo Viewer. The preview accepts 128 project files and 512 KiB of combined source and path names. An oversized model falls back to a snapshot.

For generated projects, call `preview_kcl` with a `project_files` map and an optional `entrypoint`. For example:

```json
{
  "project_files": {
    "main.kcl": "import length from 'dimensions.kcl'\nprofile = sketch(on = XY) { c = circle(center = [0mm, 0mm], start = [length, 0mm]) }\npart = extrude(region(segments = [profile.c]), length = length)",
    "dimensions.kcl": "export length = 20mm"
  },
  "entrypoint": "main.kcl"
}
```

Run `npm ci`, `npm test`, and `npm run build` in this directory after editing the viewer. Commit the regenerated HTML under `src/zoo_mcp/assets/` so Python installers and standalone binaries can serve the component without Node. The host loads the resource via authenticated MCP; camera controls run locally. The tool returns a snapshot alongside bounded GLB data in result metadata.
