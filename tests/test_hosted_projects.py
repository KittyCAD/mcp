"""Hosted tool calls backed by the HTTP Project API, without a persistent project."""

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ImageContent, TextContent

from tests.test_evaluate_kcl import bindings as bindings  # noqa: PLC0414
from tests.test_project_filesystem import PROJECT_ID, ProjectAPI, project_zip
from tests.test_project_filesystem import api as api  # noqa: PLC0414
from zoo_mcp import server
from zoo_mcp.client_config import ZooClientConfig, use_client_config
from zoo_mcp.server import hosted_mcp, mcp

pytestmark = pytest.mark.asyncio

CONFIG = ZooClientConfig("test-token", "https://api.example.test/custom/")
FORMATS = [
    {"format": fmt, "destination_dir": f"exports/{fmt}"} for fmt in ("step", "stl")
]


async def evaluate(**args):
    with use_client_config(CONFIG):
        return await hosted_mcp.call_tool(
            "evaluate_kcl", {"project_id": PROJECT_ID, **args}
        )


async def test_catalog_only_changes_hosted_file_tools():
    hosted = {tool.name: tool for tool in await hosted_mcp.list_tools()}
    local = {tool.name: tool for tool in await mcp.list_tools()}
    assert hosted.keys() == local.keys()
    for name, tool in local.items():
        inputs = tool.input_schema["properties"]
        if not inputs.keys() & {
            "kcl_path",
            "input_file",
            "output_path",
            "destination",
        } or name.startswith("project_"):
            assert hosted[name] == tool
            continue
        assert "project_id" not in inputs
        assert {"project_id", "expected_revision"} <= hosted[name].input_schema[
            "properties"
        ].keys()
        assert "project-relative" in (hosted[name].description or "")
    assert "authorized file-editing" not in (hosted["evaluate_kcl"].description or "")
    effects = hosted["create_cloud_project"].annotations
    assert effects is not None
    assert effects.read_only_hint is False
    assert effects.destructive_hint is False


@pytest.mark.parametrize("sample", [False, True])
async def test_create_personal_or_library_project(httpx_mock, sample):
    args = {"title": "My project"}
    remote = ProjectAPI()
    if sample:
        args.update(sample_name=PROJECT_ID[6:], library_id=PROJECT_ID[6:])
        httpx_mock.add_response(
            url=f"https://api.zoo.dev/projects/public/{PROJECT_ID[6:]}/download?format=zip",
            content=project_zip(
                [*remote.files.items(), ("thumbnail.png", b"old-preview")]
            ),
        )
    else:
        args["files"] = {"main.kcl": "// main", "parts/plate.kcl": "// café"}
    httpx_mock.add_response(
        method="POST",
        url=CONFIG.base_url + "user/projects",
        json=remote.metadata(),
        status_code=201,
    )
    with use_client_config(CONFIG):
        result = await hosted_mcp.call_tool("create_cloud_project", args)
    assert not result.is_error
    assert isinstance(result.content[0], TextContent)
    data = json.loads(result.content[0].text)
    assert result.structured_content == data
    assert data["project_id"] == PROJECT_ID and data["revision"] == "1"
    assert set(data["files"]) == set(remote.files)
    *downloads, post = httpx_mock.get_requests()
    assert post.headers["Authorization"] == "Bearer test-token"
    assert b"private" in post.content and b"main.kcl" in post.content
    if sample:
        assert len(downloads) == 1 and "Authorization" not in downloads[0].headers
        assert b"old-preview" not in post.content
        assert b"parts/a.bin" in post.content and b"\xff\x00" in post.content
        assert PROJECT_ID[6:].encode() in post.content
    else:
        assert not downloads
        assert "café".encode() in post.content
        assert PROJECT_ID[6:].encode() not in post.content


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"files": {"part.kcl": ""}},
        {"files": {"main.kcl": ""}, "sample_name": PROJECT_ID[6:]},
        {"files": {"main.kcl": "", "../escape": ""}},
        {"files": {"main.kcl": "", "C:/escape": ""}},
        {"files": {"main.kcl": "", "part": "", "part/sub.kcl": ""}},
    ],
)
async def test_bad_create_never_posts(api, args):
    with pytest.raises(ToolError):
        await hosted_mcp.call_tool("create_cloud_project", {"title": "gear", **args})
    assert not api.requests


async def test_reject_unsafe_aquarium_dependency_before_create(httpx_mock):
    httpx_mock.add_response(
        content=project_zip([("main.kcl", b""), ("../escape", b"bad")])
    )
    with pytest.raises(ToolError, match="project-relative"):
        await hosted_mcp.call_tool(
            "create_cloud_project", {"title": "gear", "sample_name": PROJECT_ID[6:]}
        )
    assert len(httpx_mock.get_requests()) == 1


async def test_inline_preview_needs_no_project(api, bindings):
    result = await hosted_mcp.call_tool(
        "evaluate_kcl",
        {
            "kcl_code": "x = 1",
            "snapshot_request": {},
            "physical_properties_request": {"properties": ["volume"]},
        },
    )
    assert not result.is_error
    assert "cloud_project" not in result.structured_content
    assert isinstance(result.content[1], ImageContent)
    assert not api.requests


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("format_kcl", {"kcl_path": "main.kcl"}),
        ("calculate_bounding_box_cad", {"input_file": "/tmp/plate.step"}),
        ("evaluate_kcl", {"kcl_code": "x=1", "exports": FORMATS}),
        ("snapshot", {"session_id": "s", "output_path": "shot.jpg"}),
        (
            "use_job_execution_artifact",
            {"action": "download", "destination": "job.zip"},
        ),
        ("mock_execute_kcl", {"kcl_code": 'import "../file.kcl"'}),
    ],
)
async def test_hosted_cannot_read_or_write_worker_paths(api, name, args):
    with pytest.raises(ToolError, match="project_id|imports require"):
        await hosted_mcp.call_tool(name, args)
    assert not api.requests


@pytest.mark.parametrize(
    "path",
    [
        "/tmp/main.kcl",
        " ../main.kcl",
        "C:\\tmp\\main.kcl",
        "~/main.kcl",
        "..\\x",
        "\x00",
        "/",
    ],
)
async def test_invalid_export_directories_never_reach_engine(api, bindings, path):
    with pytest.raises(ToolError):
        await evaluate(exports=[{"format": "step", "destination_dir": path}])
    bindings.opened.assert_not_awaited()
    assert not api.uploads


async def test_project_exports_share_one_guarded_update_and_keep_dependencies(
    api, bindings
):
    api.files["main.kcl"] = b'import "parts/plate.kcl"'
    api.files["parts/plate.kcl"] = b"x = 1"
    original = api.files.copy()
    result = await evaluate(
        kcl_path="main.kcl", expected_revision="1", exports=FORMATS, snapshot_request={}
    )
    assert not result.is_error
    data = result.structured_content
    assert (
        isinstance(result.content[0], TextContent)
        and json.loads(result.content[0].text) == data
    )
    assert isinstance(result.content[1], ImageContent)
    assert "zoo-checkout-" not in result.model_dump_json()
    saved = ["exports/step/model.step", "exports/stl/model.stl"]
    assert data["cloud_project"] == {
        "project_id": PROJECT_ID,
        "revision": "2",
        "saved_files": saved,
    }
    assert [item["files"][0] for item in data["exports"]] == saved
    assert api.files == original | dict.fromkeys(saved, b"model")
    assert len(api.uploads) == 1 and api.uploads[0][0]["expected_revision"] == "1"
    bindings.opened.assert_awaited_once()


async def test_read_only_checkout_and_stale_revision_do_not_write(api, bindings):
    api.editable = False
    response = await evaluate(physical_properties_request={"properties": ["volume"]})
    assert (
        response.structured_content["inspection"]["physical_properties"]["volume"][
            "value"
        ]
        == 12.5
    )
    assert response.structured_content["cloud_project"]["saved_files"] == []
    with pytest.raises(ToolError, match="cannot edit"):
        await evaluate(exports=FORMATS)
    with pytest.raises(ToolError, match="changed"):
        await evaluate(expected_revision="0")
    bindings.opened.assert_awaited_once()
    assert not api.uploads


async def test_export_conflict_never_replays(api, bindings):
    api.failure = "conflict"
    with pytest.raises(ToolError, match="changed since checkout"):
        await evaluate(exports=FORMATS)
    assert len(api.uploads) == 1
    assert api.files["concurrent.txt"] and "exports/step/model.step" not in api.files


async def test_successful_bundles_survive_independent_collisions(api, bindings):
    api.files["exports/step/model.step"] = b"existing"
    result = await evaluate(exports=FORMATS)
    assert result.is_error
    assert result.structured_content["cloud_project"]["saved_files"] == [
        "exports/stl/model.stl"
    ]
    assert api.files["exports/step/model.step"] == b"existing"
    assert len(api.uploads) == 1


async def test_format_syncs_only_changes_and_skips_noop(api):
    args = {"project_id": PROJECT_ID, "kcl_path": "parts/a.kcl"}
    api.files["parts/a.kcl"] = b"x=1"
    api.files["parts/other.kcl"] = b"y=2"
    for files in [["parts/a.kcl"], []]:
        result = await hosted_mcp.call_tool("format_kcl", args)
        assert result.structured_content["cloud_project"]["saved_files"] == files
    assert len(api.uploads) == 1
    assert (
        api.files["parts/a.kcl"] == b"x = 1\n"
        and api.files["parts/other.kcl"] == b"y=2"
    )


async def test_failed_formatter_never_syncs_partial_changes(api, monkeypatch):
    staged = []

    async def fail(*, kcl_path, **kwargs):
        staged.append(Path(kcl_path))
        (staged[0] / "main.kcl").write_text("partial")
        raise ValueError(f"bad input {kcl_path}")

    monkeypatch.setattr(server, "zoo_format_kcl", fail)
    with pytest.raises(ToolError, match="bad input") as error:
        await hosted_mcp.call_tool(
            "format_kcl", {"project_id": PROJECT_ID, "kcl_path": "."}
        )
    assert "zoo-checkout-" not in str(error.value)
    assert not staged[0].exists() and not api.uploads


async def test_conversion_saves_only_the_requested_file_and_removes_checkout(
    api, monkeypatch
):
    api.files["input.stl"] = b"mesh"
    staged = []

    async def convert(*, input_file, export_path, export_format):
        assert Path(input_file).read_bytes() == b"mesh" and export_format == "step"
        target = Path(export_path)
        staged.append(target)
        target.write_bytes(b"solid")
        target.with_suffix(".scratch").write_bytes(b"scratch")
        return target

    monkeypatch.setattr(server, "zoo_convert_cad_file", convert)
    args = {
        "project_id": PROJECT_ID,
        "input_file": "input.stl",
        "export_path": "converted/out.step",
    }
    result = await hosted_mcp.call_tool("convert_cad_file", args)
    assert result.structured_content["result"] == "converted/out.step"
    assert not staged[0].exists()
    assert (
        api.files["converted/out.step"] == b"solid"
        and "converted/out.scratch" not in api.files
    )
    with pytest.raises(ToolError, match="already exists"):
        await hosted_mcp.call_tool("convert_cad_file", args)
    assert len(api.uploads) == 1


async def test_snapshot_returns_relative_path(api, monkeypatch):
    monkeypatch.setattr(server, "zoo_snapshot", AsyncMock(return_value=b"jpeg"))
    result = await hosted_mcp.call_tool(
        "snapshot",
        {"project_id": PROJECT_ID, "session_id": "s", "output_path": "views/view.jpg"},
    )
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == "views/view.jpg"
    assert api.files["views/view.jpg"] == b"jpeg"


async def test_direct_project_write_does_not_retry_a_conflict(api):
    api.failure = "conflict"
    with pytest.raises(ToolError, match="changed while saving"):
        await hosted_mcp.call_tool(
            "project_write_file",
            {"project_id": PROJECT_ID, "path": "main.kcl", "contents": "new"},
        )
    assert len(api.uploads) == 1 and api.files["main.kcl"] == b"// main"


@pytest.mark.parametrize("save", [True, False])
async def test_session_artifact_graph_is_only_saved_on_request(
    api, bindings, tmp_path, monkeypatch, save
):
    from zoo_mcp import zoo_tools

    graph = tmp_path / "local.json"
    graph.write_bytes(b"{}")
    execute = AsyncMock(return_value=graph)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", execute)
    args = {"session_id": "session", "project_id": PROJECT_ID}
    if save:
        args["artifact_graph_path"] = "geometry/graph.json"
    with use_client_config(CONFIG):
        result = await hosted_mcp.call_tool("execute_kcl", args)
    assert not result.is_error and not graph.exists()
    assert str(tmp_path) not in result.model_dump_json()
    data = result.structured_content["result"]
    if save:
        assert data["path_artifact_graph"] == "geometry/graph.json"
        assert api.files["geometry/graph.json"] == b"{}"
    else:
        assert "path_artifact_graph" not in data and not api.uploads


async def test_lint_one_file_excludes_unrelated_files(api, monkeypatch):
    from types import SimpleNamespace

    import kcl

    monkeypatch.setattr(
        kcl,
        "lint_and_fix_families",
        lambda code, _families: SimpleNamespace(new_code=code + "\n", unfixed_lints=[]),
    )
    api.files["other.kcl"] = b"// unchanged"
    result = await hosted_mcp.call_tool(
        "lint_and_fix_kcl", {"project_id": PROJECT_ID, "kcl_path": "main.kcl"}
    )
    assert not result.is_error
    assert (
        api.files["main.kcl"] == b"// main\n"
        and api.files["other.kcl"] == b"// unchanged"
    )


async def test_cancellation_removes_checkout_without_syncing(api, monkeypatch):
    import asyncio

    staged = []

    async def cancelled(*, kcl_path, **kwargs):
        staged.append(Path(kcl_path))
        staged[0].write_text("changed")
        raise asyncio.CancelledError

    monkeypatch.setattr(server, "zoo_format_kcl", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await hosted_mcp.call_tool("format_kcl", {"project_id": PROJECT_ID})
    assert not staged[0].exists() and not api.uploads


@pytest.mark.parametrize(
    "tool", ["mock_execute_kcl", "visualize_sketch", "get_sketch_constraint_status"]
)
async def test_project_dependencies_cannot_leave_the_checkout(api, tool):
    api.files["main.kcl"] = b'import "../outside.kcl"'
    with pytest.raises(ToolError, match="outside the project"):
        await hosted_mcp.call_tool(tool, {"project_id": PROJECT_ID})
    assert not api.uploads


async def test_failed_upload_is_never_retried(api, bindings):
    api.failure = "timeout_after"
    with pytest.raises(ToolError, match="may have completed"):
        await evaluate(exports=FORMATS)
    assert len(api.uploads) == 1


async def test_job_input_and_download_use_project_files(api, monkeypatch, tmp_path):
    from contextlib import asynccontextmanager
    from uuid import uuid4

    from zoo_mcp.execution_jobs import UploadedInput

    artifact = tmp_path / "job-output"
    artifact.write_bytes(b"job-output")

    class Client:
        async def upload(self, path):
            assert path.read_bytes() == api.files["parts/a.bin"]
            return UploadedInput(id=uuid4(), byte_length=2, sha256="a" * 64)

        async def artifact(self, *_args):
            return UploadedInput(
                id=uuid4(), byte_length=artifact.stat().st_size, sha256="b" * 64
            )

        @asynccontextmanager
        async def download(self, *_args):
            yield artifact

    @asynccontextmanager
    async def client():
        yield Client()

    monkeypatch.setattr(server, "execution_client", client)
    upload = await hosted_mcp.call_tool(
        "upload_job_execution_input",
        {"project_id": PROJECT_ID, "input_file": "parts/a.bin"},
    )
    assert upload.structured_content["byte_length"] == 2 and not api.uploads
    result = await hosted_mcp.call_tool(
        "use_job_execution_artifact",
        {
            "project_id": PROJECT_ID,
            "job_id": str(uuid4()),
            "artifact_id": str(uuid4()),
            "action": "download",
            "destination": "job/result.bin",
        },
    )
    assert result.structured_content["destination"] == "job/result.bin"
    assert api.files["job/result.bin"] == artifact.read_bytes()
