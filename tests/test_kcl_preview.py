import base64
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from mcp.types import CallToolResult, InputRequiredResult, TextContent

from zoo_mcp import kcl_preview
from zoo_mcp.server import mcp
from zoo_mcp.utils.kcl_project import load_kcl_project
from zoo_mcp.zoo_tools import (
    KclExecutionInspection,
    KclExecutionStage,
    KclExportResult,
    ResultZooEvaluateKcl,
)


async def call_preview(arguments: dict) -> CallToolResult:
    result = await mcp.call_tool("preview_kcl", arguments)
    assert isinstance(result, CallToolResult)
    return result


@pytest.mark.asyncio
async def test_preview_resource_and_empty_picker():
    tools = await mcp.list_tools()
    tool = next(tool for tool in tools if tool.name == "preview_kcl")
    assert tool.meta is not None
    assert tool.meta["ui"]["resourceUri"] == kcl_preview.RESOURCE_URI
    contents = await mcp.read_resource(kcl_preview.RESOURCE_URI)
    assert not isinstance(contents, InputRequiredResult)
    (item,) = contents
    assert item.mime_type == "text/html;profile=mcp-app"
    assert item.meta is not None
    assert item.meta["ui"]["domain"] == "https://zoo.dev"
    assert isinstance(item.content, str) and "<canvas" in item.content
    assert not (await call_preview({})).is_error


@pytest.mark.asyncio
@pytest.mark.parametrize("large_glb", [True, False])
async def test_preview_captures_imports_and_removes_temporary_files(
    monkeypatch, large_glb
):
    project = {
        "widget/main.kcl": 'import width from "lib/main.kcl"',
        "widget/lib/main.kcl": 'export import width from "dimensions.kcl"',
        "widget/lib/dimensions.kcl": "export width = 20mm",
    }
    export_dir = None

    async def evaluate(*, kcl_code, kcl_path, snapshot_request, exports):
        nonlocal export_dir
        assert kcl_code is None
        captured = load_kcl_project(kcl_path)
        assert captured.files == {
            name.removeprefix("widget/"): value.encode()
            for name, value in project.items()
        }
        export_dir = Path(exports[0].destination_dir)
        export_dir.mkdir()
        glb = export_dir / "output.glb"
        glb.write_bytes(
            b"glTF" if not large_glb else bytes(kcl_preview.MAX_GLB_BYTES + 1)
        )
        stage = KclExecutionStage("succeeded", "")
        return ResultZooEvaluateKcl(
            True,
            "OK",
            stage,
            stage,
            inspection=KclExecutionInspection(rendered_snapshot=b"jpeg"),
            exports=[
                KclExportResult(
                    "glb", str(export_dir), status="succeeded", files=[str(glb)]
                )
            ],
        )

    monkeypatch.setattr(kcl_preview, "zoo_evaluate_kcl", evaluate)
    result = await call_preview(
        {"project_files": project, "entrypoint": "widget/main.kcl"}
    )
    assert not result.is_error
    assert result.content[1].type == "image"
    assert not result.structured_content
    assert export_dir is not None and not export_dir.parent.exists()
    assert isinstance(result.content[0], TextContent)
    if large_glb:
        assert result.meta is None and "limit" in result.content[0].text
    else:
        assert result.meta is not None
        assert base64.b64decode(result.meta["glb"]) == b"glTF"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    [
        {"entrypoint": "main.kcl"},
        {"project_files": {}},
        {"project_files": {"a.kcl": "", "b.kcl": ""}},
        {"kcl_code": "x=1", "project_files": {}},
        {"project_files": {"../outside.kcl": "x=1"}},
        {"project_files": {"/abs.kcl": "x=1"}},
        {"project_files": {"C:\\outside.kcl": "x=1"}},
        {"project_files": {"main.kcl": "x"}, "entrypoint": "../main.kcl"},
        {"kcl_code": "x" * (kcl_preview.MAX_SOURCE_BYTES + 1)},
    ],
)
async def test_invalid_preview_input_stops_before_evaluation(monkeypatch, arguments):
    evaluator = AsyncMock()
    monkeypatch.setattr(kcl_preview, "zoo_evaluate_kcl", evaluator)
    assert (await call_preview(arguments)).is_error
    evaluator.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_project_import_reports_file():
    result = await call_preview(
        {"project_files": {"main.kcl": 'import width from "missing.kcl"\nx = width'}},
    )
    assert result.is_error
    assert isinstance(result.content[0], TextContent)
    assert "missing.kcl" in result.content[0].text
    assert "zoo-preview-" not in result.content[0].text
