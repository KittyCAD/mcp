"""Project-relative file arguments for the hosted MCP catalog and worker.

The local server still owns argument validation, execution and result types.
Only the hosted entry points translate paths. No checkout survives a tool call.
"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from kittycad.models import FileExportFormat
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, TextContent, Tool
from pydantic import TypeAdapter, ValidationError

from zoo_mcp import ZooMCPException
from zoo_mcp.client_config import hosted_call
from zoo_mcp.utils.async_utils import run_blocking
from zoo_mcp.utils.kcl_project import check_inline_imports, load_kcl_project
from zoo_mcp.zoo_tools import (
    MAX_PROJECT_BYTES,
    KclExportRequest,
    ProjectFileSystem,
    ProjectSnapshot,
    _project_path,
)

_EDIT = {"format_kcl", "lint_and_fix_kcl"}
_KCL = _EDIT | {
    "mock_execute_kcl",
    "execute_kcl",
    "evaluate_kcl",
    "visualize_sketch",
    "get_sketch_constraint_status",
}
_INPUT = {
    "calculate_center_of_mass",
    "calculate_mass",
    "calculate_surface_area",
    "calculate_volume",
    "calculate_bounding_box_cad",
    "calculate_cad_physical_properties",
    "convert_cad_file",
    "import_cad_file",
    "upload_job_execution_input",
}
_OUTPUT = {
    "execute_kcl": "artifact_graph_path",
    "convert_cad_file": "export_path",
    "snapshot": "output_path",
    "visualize_sketch": "output_path",
    "use_job_execution_artifact": "destination",
}
_PROJECT_TOOLS = _KCL | _INPUT | _OUTPUT.keys()
_GUIDANCE = (
    "Hosted Zoo cannot access client paths. Use project_id='cloud:<uuid>' and "
    "project-relative paths. Find existing designs with list_cloud_projects. "
    "Use create_cloud_project only for a requested save or export."
)
_DESCRIPTIONS = {
    "execute_kcl": (
        "Execute inline kcl_code or a project's kcl_path. Pass session_id to "
        "replace an open session's scene and optionally save its artifact graph "
        "to artifact_graph_path. Prefer evaluate_kcl for snapshots, "
        "measurements and exports. Use create_cloud_project to save editable source."
    ),
    "evaluate_kcl": (
        "Execute KCL once. For quick measurements and previews pass self-contained "
        "kcl_code and omit project_id. snapshot_request={} returns an inline isometric image. "
        "For imports use project_id and kcl_path (defaults to the project entrypoint). "
        "For requested exports supply project_id and a separate relative destination_dir "
        "per format, e.g. exports/step. Successful outputs are saved together. "
        "Existing files are never overwritten. Check each output status and "
        "report cloud_project.project_id, revision and saved_files."
    ),
    "convert_cad_file": (
        "Convert input_file to a new project file. Specify export_path including "
        "the extension matching export_format (default step)."
    ),
    "upload_job_execution_input": (
        "Upload a project file and use the returned ID as an input to submit_job_execution."
    ),
    "use_job_execution_artifact": (
        "Read a job output inline (optional byte offset for text) or use "
        "action='download' with project_id and a new relative destination filename."
    ),
}
_EXPORTS = TypeAdapter(list[KclExportRequest])


def file_tool_error(message: str) -> str:
    """Preserve local text errors, but abort hosted calls before any sync."""
    if hosted_call.get():
        raise ZooMCPException(message)
    return message


def _hosted_tool(original: Tool) -> Tool:
    if original.name not in _PROJECT_TOOLS:
        return original
    tool = original.model_copy(deep=True)
    fields = tool.input_schema["properties"]
    fields["project_id"] = {
        "type": "string",
        "description": "Zoo cloud:<uuid> project for all file paths.",
    }
    fields["expected_revision"] = {
        "type": "string",
        "description": "Require this project revision before execution.",
    }
    description = _DESCRIPTIONS.get(tool.name, tool.description or "")
    if tool.name in {"snapshot", "visualize_sketch"}:
        description = description.split("output_path:")[0].rstrip()
        suffix = ".png" if tool.name == "visualize_sketch" else ".jpg"
        description += f"\n    output_path: Omit for inline image, or save to a new relative {suffix} filename."
        if tool.name == "visualize_sketch":
            description += (
                "\n    instance_index: Zero-based creation order for repeated names."
            )
    if tool.name in _INPUT:
        tool.input_schema.setdefault("required", []).append("project_id")
    if tool.name == "execute_kcl":
        fields["artifact_graph_path"] = {
            "type": "string",
            "description": "Optional new project filename for a session's JSON graph.",
        }
    if tool.name == "convert_cad_file":
        fields["export_path"] = {"type": "string"}
        fields["export_format"] = {
            "enum": [f.value for f in FileExportFormat],
            "default": "step",
            "type": "string",
        }
        tool.input_schema["required"].remove("export_format")
    if tool.name in _KCL:
        fields["kcl_path"]["description"] = (
            "Project-relative source path. For a single snippet use kcl_code instead."
        )
    tool.description = description + "\n\n" + _GUIDANCE
    if tool.output_schema is not None:
        tool.output_schema["properties"]["cloud_project"] = {
            "type": "object",
            "properties": {
                "project_id": {"type": "string"},
                "revision": {"type": "string"},
                "saved_files": {"type": "array", "items": {"type": "string"}},
            },
        }
    return tool


def _relative(value: Any, *, root_allowed: bool = False) -> str:
    if not isinstance(value, str) or value.strip().startswith(("/", "\\", "~")):
        raise ZooMCPException(_GUIDANCE)
    path = _project_path(value)
    if not path and not (root_allowed and value == "."):
        raise ZooMCPException("Provide a project-relative filename.")
    return path


def _stage_arguments(
    name: str, args: dict, root: Path, snapshot: ProjectSnapshot
) -> Path | None:
    """Translate only known path fields. Never treat arbitrary strings as paths."""
    source = None
    if name in _INPUT or (name in _KCL and args.get("kcl_code") is None):
        field = "input_file" if name in _INPUT else "kcl_path"
        relative = args.get(field)
        if relative is None and field == "kcl_path":
            relative = snapshot.metadata["entrypoint_path"]
        source = root / _relative(relative, root_allowed=field == "kcl_path")
        if not source.is_file() and not (field == "kcl_path" and source.is_dir()):
            raise ZooMCPException(
                "Project file not found. Use project_readdir to inspect the selected project."
            )
        if name in {
            "get_sketch_constraint_status",
            "visualize_sketch",
            "mock_execute_kcl",
        }:
            # These direct bindings do not use evaluate_kcl's dependency capture.
            load_kcl_project(source)
        args[field] = str(source)

    if name == "evaluate_kcl" and args.get("exports"):
        try:
            exports = _EXPORTS.validate_python(args["exports"])
        except ValidationError as exc:
            raise ZooMCPException(
                "Provide exports as a list of format and destination_dir pairs."
            ) from exc
        directories: list[Path] = []
        args["exports"] = []
        for request in exports:
            directory = root / _relative(request.destination_dir)
            if any(
                directory.is_relative_to(d) or d.is_relative_to(directory)
                for d in directories
            ):
                raise ZooMCPException(
                    "Use separate, non-overlapping export directories."
                )
            if directory.is_file() or any(
                p.is_file() for p in directory.parents if p.is_relative_to(root)
            ):
                raise ZooMCPException("A project file blocks the export directory.")
            directories.append(directory)
            args["exports"].append(
                {"format": request.format, "destination_dir": str(directory)}
            )

    field = _OUTPUT.get(name)
    if field and args.get(field) is not None:
        target = root / _relative(args[field])
        if name == "convert_cad_file":
            fmt = args.get("export_format") or "step"
            if (
                not isinstance(fmt, str)
                or fmt not in {f.value for f in FileExportFormat}
                or target.suffix != "." + fmt
            ):
                raise ZooMCPException(
                    "Use an export_path filename with an extension matching export_format."
                )
            args["export_format"] = fmt
        if target.exists():
            raise ZooMCPException(
                "Destination already exists. Choose a new project filename."
            )
        target.parent.mkdir(parents=True, exist_ok=True)
        args[field] = str(target)
        return target
    return source if name in _EDIT else None


def _changes(
    root: Path, snapshot: ProjectSnapshot, files: list[Path]
) -> dict[str, bytes]:
    changes: dict[str, bytes] = {}
    remaining = MAX_PROJECT_BYTES - sum(map(len, snapshot.files.values()))
    for file in files:
        if (
            not file.resolve().is_relative_to(root)
            or file.is_symlink()
            or not file.is_file()
        ):
            raise ZooMCPException(
                "A requested output is missing or outside the project."
            )
        path = file.relative_to(root).as_posix()
        old = snapshot.files.get(path)
        remaining += len(old or b"") - file.stat().st_size
        if remaining < 0:
            raise ZooMCPException("Saved outputs exceed the project size limit.")
        content = file.read_bytes()
        if content != old:
            changes[path] = content
    return changes


def _project_result(
    name: str, result: CallToolResult, root: Path, project: dict
) -> CallToolResult:
    """Keep existing result fields and images, removing temporary worker paths."""

    def relative(text: str) -> str:
        return text.replace(str(root) + "/", "").replace(str(root), ".")

    data = result.structured_content or {}
    if data:
        data = json.loads(relative(json.dumps(data)))
    data["cloud_project"] = project
    result.structured_content = data
    for item in result.content:
        if isinstance(item, TextContent):
            item.text = relative(item.text)
    if (
        name in {"evaluate_kcl", "use_job_execution_artifact"}
        and result.content
        and isinstance(result.content[0], TextContent)
    ):
        result.content[0].text = json.dumps(data)
    else:
        result.content.append(
            TextContent(type="text", text=json.dumps({"cloud_project": project}))
        )
    return result


class HostedProjectTools:
    """Hosted adapter for a shared Zoo MCP server. All state belongs to one call."""

    def __init__(self, server: MCPServer):
        self.server = server

    async def list_tools(self) -> list[Tool]:
        return [_hosted_tool(tool) for tool in await self.server.list_tools()]

    async def call_tool(self, name: str, arguments: dict) -> CallToolResult:
        args = arguments.copy()
        if name not in _PROJECT_TOOLS:
            return await self._invoke(name, args)

        project_id = args.pop("project_id", None)
        revision = args.pop("expected_revision", None)
        if revision is not None and (not isinstance(revision, str) or not project_id):
            raise ZooMCPException(
                "expected_revision requires a project_id and a revision string."
            )
        if name in _KCL and args.get("kcl_code") is not None:
            if args.get("kcl_path") is not None:
                raise ZooMCPException("Provide only one of kcl_code and kcl_path.")
            if isinstance(args["kcl_code"], str):
                check_inline_imports(args["kcl_code"])
        output = _OUTPUT.get(name)
        write = (
            (name in _EDIT and args.get("kcl_code") is None)
            or (output is not None and args.get(output) is not None)
            or (name == "evaluate_kcl" and bool(args.get("exports")))
        )
        if name == "execute_kcl" and write and not args.get("session_id"):
            raise ZooMCPException(
                "Saving an artifact graph requires a modeling session_id."
            )
        if name == "convert_cad_file" and not args.get("export_path"):
            raise ZooMCPException(
                "Supply project_id and a project-relative export_path filename."
            )
        if project_id is None:
            if (
                name in _INPUT
                or write
                or (name in _KCL and args.get("kcl_code") is None)
            ):
                raise ZooMCPException(
                    _GUIDANCE + " For self-contained KCL pass kcl_code directly."
                )
            return await self._invoke(name, args)
        if not isinstance(project_id, str):
            raise ZooMCPException(_GUIDANCE)

        fs = ProjectFileSystem(project_id, expected_revision=revision)
        with TemporaryDirectory(prefix="zoo-checkout-") as tmp:
            root = Path(tmp).resolve() / "project"
            try:
                snapshot = await fs.checkout(root, writable=write)
                target = await run_blocking(
                    _stage_arguments, name, args, root, snapshot
                )
                result = await self._invoke(name, args)
                project = {
                    "project_id": project_id,
                    "revision": snapshot.revision,
                    "saved_files": [],
                }
                files: list[Path] = []
                if name == "evaluate_kcl":
                    # A snapshot or another export can fail independently.
                    for export in (result.structured_content or {}).get("exports", []):
                        if export["status"] == "succeeded":
                            files.extend(Path(path) for path in export["files"])
                elif target is not None and not result.is_error:
                    if target.is_dir():
                        files = [
                            root / path
                            for path in snapshot.files
                            if path.endswith(".kcl")
                            and (root / path).is_relative_to(target)
                        ]
                    else:
                        files = [target]
                if files:
                    changes = await run_blocking(_changes, root, snapshot, files)
                    project["revision"] = await fs.save_changes(snapshot, changes)
                    project["saved_files"] = sorted(changes)
                return _project_result(name, result, root, project)
            except ToolError as exc:
                raise ZooMCPException(
                    str(exc).replace(str(root) + "/", "").replace(str(root), ".")
                ) from exc
            except OSError as exc:
                raise ZooMCPException(
                    "Cannot stage project files. Check relative paths and project size."
                ) from exc

    async def _invoke(self, name: str, args: dict) -> CallToolResult:
        graph = args.pop("artifact_graph_path", None) if name == "execute_kcl" else None
        token = hosted_call.set(True)
        try:
            result = await self.server.call_tool(name, args)
        finally:
            hosted_call.reset(token)
        if not isinstance(result, CallToolResult):
            raise ZooMCPException("The hosted tool requires additional input.")
        if name == "execute_kcl" and result.structured_content:
            data = result.structured_content["result"]
            temporary = data.pop("path_artifact_graph", None)
            if temporary is not None:
                if graph is None:
                    Path(temporary).unlink(missing_ok=True)
                else:
                    Path(temporary).replace(graph)
                    data["path_artifact_graph"] = graph
                result.content = [TextContent(type="text", text=json.dumps(data))]
        return result
