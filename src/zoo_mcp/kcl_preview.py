"""A sandboxed MCP App for inspecting one KCL file or a project of KCL modules."""

import base64
import posixpath
from importlib.resources import files
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult, TextContent, ToolAnnotations

from zoo_mcp.utils.async_utils import run_blocking
from zoo_mcp.utils.image_utils import encode_image
from zoo_mcp.utils.kcl_project import iter_kcl_imports
from zoo_mcp.zoo_tools import KclExportRequest, KclSnapshotRequest, zoo_evaluate_kcl

RESOURCE_URI = "ui://zoo/kcl-preview/v1.html"
MIME_TYPE = "text/html;profile=mcp-app"
RESOURCE_META = {
    "ui": {
        "domain": "https://zoo.dev",
        "csp": {"connectDomains": [], "resourceDomains": []},
    }
}
MAX_SOURCE_BYTES = 512 * 1024
MAX_FILES = 128
MAX_GLB_BYTES = 2 * 1024 * 1024


def _valid_path(name: str) -> bool:
    return (
        len(name.encode()) <= 1024
        and not any(ord(c) < 32 or c in '\\:<>"|?*' for c in name)
        and all(
            part
            and not part.endswith((".", " "))
            and not PureWindowsPath(part).is_reserved()
            for part in name.split("/")
        )
        and (name.endswith(".kcl") or name.split("/")[-1] == "project.toml")
    )


def _write_project(root: Path, project: dict[str, str], entrypoint: str | None) -> Path:
    if not 1 <= len(project) <= MAX_FILES:
        raise ValueError(f"Provide between 1 and {MAX_FILES} project files.")
    if any(not _valid_path(name) for name in project):
        raise ValueError(
            "Use relative project paths to .kcl files and optional project.toml."
        )
    if (
        sum(
            len(name.encode()) + len(source.encode())
            for name, source in project.items()
        )
        > MAX_SOURCE_BYTES
    ):
        raise ValueError("The project exceeds the 512 KiB source limit.")
    if entrypoint is None:
        modules = [name for name in project if name.endswith(".kcl")]
        if "main.kcl" in project:
            entrypoint = "main.kcl"
        elif len(modules) == 1:
            entrypoint = modules[0]
        else:
            raise ValueError("Choose the entrypoint .kcl file for this project.")
    if entrypoint not in project or not entrypoint.endswith(".kcl"):
        raise ValueError(
            "The entrypoint must name a .kcl file in the supplied project."
        )
    # Report missing modules using the user's paths before the engine stages a copy.
    pending = [entrypoint]
    visited = set()
    while pending:
        module = pending.pop()
        if module in visited:
            continue
        visited.add(module)
        for _, _, imported in iter_kcl_imports(project[module]):
            name = posixpath.normpath(
                posixpath.join(posixpath.dirname(module), imported.replace("\\", "/"))
            )
            if name not in project:
                raise ValueError(
                    f"{module} imports {imported!r}. Include that file in the selected project."
                )
            if name.endswith(".kcl"):
                pending.append(name)
    for name, source in project.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            with dest.open("xb") as f:
                f.write(source.encode())
        except FileExistsError as error:
            raise ValueError(
                "Project paths must be unique on this filesystem."
            ) from error
    return root / entrypoint


def _reply(message: str, *, error: bool = False) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=message)], is_error=error
    )


async def preview_kcl(
    kcl_code: str | None = None,
    project_files: dict[str, str] | None = None,
    entrypoint: str | None = None,
) -> CallToolResult:
    """Show an interactive 3D preview of KCL. Pass self-contained kcl_code, or
    project_files mapping relative paths to source text for a project with imports.
    Set entrypoint to the project's starting .kcl file (defaults to main.kcl).
    Omit all arguments to open a local file, project folder or ZIP picker.
    Preview uses Zoo's engine and does not save changes to a cloud project.
    """
    if kcl_code is None and project_files is None and entrypoint is None:
        return _reply("Open a KCL file, project folder, or ZIP to preview it.")
    if (kcl_code is None) == (project_files is None) or (
        entrypoint is not None and project_files is None
    ):
        return _reply(
            "Provide kcl_code or project_files. An entrypoint belongs to project_files.",
            error=True,
        )
    if kcl_code is not None and (
        not kcl_code.strip() or len(kcl_code.encode()) > MAX_SOURCE_BYTES
    ):
        return _reply(
            "Provide nonempty KCL within the 512 KiB source limit.", error=True
        )

    if kcl_code is not None and next(iter_kcl_imports(kcl_code), None) is not None:
        return _reply(
            "This source imports another file. Supply project_files or open the project folder or ZIP.",
            error=True,
        )

    with TemporaryDirectory(prefix="zoo-preview-") as directory:
        root = Path(directory)
        source = None
        if project_files is not None:
            try:
                source = await run_blocking(
                    _write_project, root / "project", project_files, entrypoint
                )
            except (ValueError, OSError) as error:
                return _reply(str(error).replace(str(root) + "/", ""), error=True)

        result = await zoo_evaluate_kcl(
            kcl_code=kcl_code,
            kcl_path=source,
            snapshot_request=KclSnapshotRequest(views=("isometric",)),
            exports=[KclExportRequest("glb", str(root / "export"))],
        )
        if not result.ok:
            return _reply(
                result.message.replace(str(root / "project") + "/", ""), error=True
            )

        export = result.exports[0]
        snapshot = result.inspection.rendered_snapshot
        glb = None
        message = "Interactive KCL preview ready."
        if export.status == "succeeded" and len(export.files) == 1:
            path = Path(export.files[0])
            if path.stat().st_size <= MAX_GLB_BYTES:
                glb = base64.b64encode(await run_blocking(path.read_bytes)).decode(
                    "ascii"
                )
            else:
                message = "The model exceeds the 2 MiB interactive preview limit."
        else:
            message = "Zoo could not export this model as GLB."
        reply = _reply(message, error=glb is None and snapshot is None)
        if glb is not None:
            reply.meta = {"glb": glb}
        if snapshot:
            reply.content.append(encode_image(snapshot))
        return reply


def register_preview(mcp: MCPServer) -> None:
    mcp.resource(
        RESOURCE_URI,
        name="kcl-preview",
        title="KCL model viewer",
        mime_type=MIME_TYPE,
        meta=RESOURCE_META,
    )(preview_html)
    mcp.tool(
        title="Preview KCL in 3D",
        annotations=ToolAnnotations(
            read_only_hint=True, destructive_hint=False, open_world_hint=False
        ),
        meta={"ui": {"resourceUri": RESOURCE_URI, "visibility": ["model", "app"]}},
    )(preview_kcl)


def preview_html() -> str:
    return (
        files("zoo_mcp")
        .joinpath("assets", "kcl-preview.html")
        .read_text(encoding="utf-8")
    )
