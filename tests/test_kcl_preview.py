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
    assert item.meta["openai/widgetDomain"] == "https://viewer.zoo.dev"
    assert item.meta["ui"]["csp"]["frameDomains"] == ["https://viewer.zoo.dev"]
    assert isinstance(item.content, str) and "zoo-viewer/connect" in item.content
    picker = await call_preview({})
    assert not picker.is_error and picker.structured_content == {"mode": "picker"}


@pytest.mark.asyncio
async def test_project_and_entrypoint_reach_viewer_with_a_snapshot(monkeypatch):
    project = {
        "widget/model.kcl": 'import width from "lib/main.kcl"',
        "widget/lib/main.kcl": 'export import width from "dimensions.kcl"',
        "widget/lib/dimensions.kcl": "export width = 20mm",
    }
    entry = None

    async def evaluate(*, kcl_code, kcl_path, snapshot_request):
        nonlocal entry
        entry = kcl_path
        assert kcl_code is None
        assert load_kcl_project(entry).files == {
            name.removeprefix("widget/"): value.encode()
            for name, value in project.items()
        }
        stage = KclExecutionStage("succeeded", "")
        return ResultZooEvaluateKcl(
            True,
            "OK",
            stage,
            stage,
            inspection=KclExecutionInspection(rendered_snapshot=b"jpeg"),
        )

    monkeypatch.setattr(kcl_preview, "zoo_evaluate_kcl", evaluate)
    result = await call_preview(
        {"project_files": project, "entrypoint": "widget/model.kcl"}
    )
    assert not result.is_error
    assert result.content[1].type == "image"
    assert result.meta == {"project": project, "entrypoint": "widget/model.kcl"}
    assert result.structured_content == {
        "mode": "project",
        "entrypoint": "widget/model.kcl",
    }
    assert entry is not None and not Path(entry).exists()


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
