import base64
import hashlib
import json
from email import policy
from email.parser import BytesParser

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, TextContent
from pytest_httpx import IteratorStream

from zoo_mcp import client_config, project_artifacts
from zoo_mcp.api_call_events import capture_api_call_events
from zoo_mcp.client_config import ZooClientConfig, use_client_config
from zoo_mcp.server import mcp

BASE = "https://api.example.test/custom"
PROJECT = "00000000-0000-4000-8000-000000000001"
VERSION = "00000000-0000-4000-8000-000000000002"
ARTIFACT = "00000000-0000-4000-8000-000000000003"
TARGET = {"project_id": f"cloud:{PROJECT}", "version_id": VERSION}
IDENTITY = {**TARGET, "artifact_id": ARTIFACT}
COLLECTION = f"{BASE}/user/projects/{PROJECT}/versions/{VERSION}/artifacts"
ITEM = f"{COLLECTION}/{ARTIFACT}"
BYTES = b"\x00\xff\r\nbinary\x80"


@pytest.fixture(autouse=True)
def caller():
    with use_client_config(
        ZooClientConfig("caller-token", BASE + "/", {"X-Caller": "owner"})
    ):
        yield


def artifact(data=BYTES, **fields):
    return {
        "id": ARTIFACT,
        "project_id": PROJECT,
        "version_id": VERSION,
        "name": "output.bin",
        "kind": "test_report",
        "content_type": "application/octet-stream",
        "created_at": "2026-12-29T12:00:00Z",
        "created_by": None,
        "producer": "kcl_execution",
        "producer_version": "1.2.3",
        "metadata": {"passed": True, "checks": [1, "size", None]},
        "byte_size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        **fields,
    }


def upload(**fields):
    return {
        "name": "output.bin",
        "kind": "test_report",
        "content_type": "application/octet-stream",
        "content_base64": base64.b64encode(BYTES).decode(),
        **fields,
    }


async def call(name, arguments):
    result = await mcp.call_tool(name, arguments)
    assert isinstance(result, CallToolResult)
    assert not result.is_error and result.structured_content is not None
    return result.structured_content


@pytest.mark.asyncio
async def test_catalog():
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    for operation, needs_artifact, read_only in (
        ("list_project_artifacts", False, True),
        ("get_project_artifact", True, True),
        ("download_project_artifact", True, False),
        ("create_project_artifacts", False, False),
    ):
        tool = tools[operation]
        required = tool.input_schema["required"]
        assert {"project_id", "version_id"} <= set(required)
        assert ("artifact_id" in required) == needs_artifact
        assert tool.input_schema["properties"]["version_id"]["format"] == "uuid"
        assert tool.output_schema is not None
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is read_only
        assert tool.annotations.destructive_hint is False
        assert tool.annotations.open_world_hint is (
            operation == "create_project_artifacts"
        )
    publication = tools["create_project_artifacts"].annotations
    assert publication is not None and publication.idempotent_hint is False


@pytest.mark.asyncio
async def test_one_page_per_call_keeps_opaque_cursor_and_version(httpx_mock):
    cursor = "opaque/+ ="
    httpx_mock.add_response(json={"items": [{"id": PROJECT, "revision": VERSION}]})
    httpx_mock.add_response(json={"items": [], "next_page": cursor})
    httpx_mock.add_response(
        json={"items": [artifact(storage_key="ignored")]},
        headers={"x-api-call-id": "artifact-page"},
    )
    listing = await mcp.call_tool("list_cloud_projects", {})
    assert isinstance(listing, CallToolResult)
    assert isinstance(listing.content[0], TextContent)
    project = json.loads(listing.content[0].text)["items"][0]
    target = {"project_id": project["project_id"], "version_id": project["revision"]}
    first = await call("list_project_artifacts", {**target, "limit": 5})
    assert first == {"items": [], "next_page": cursor}
    assert len(httpx_mock.get_requests()) == 2
    with capture_api_call_events() as events:
        second = await call(
            "list_project_artifacts",
            {**target, "limit": 5, "page_token": first["next_page"]},
        )
    assert second == {"items": [artifact()], "next_page": None}
    first_request, second_request = httpx_mock.get_requests()[1:]
    assert dict(first_request.url.params) == {"limit": "5"}
    assert dict(second_request.url.params) == {"limit": "5", "page_token": cursor}
    for request in (first_request, second_request):
        assert str(request.url.copy_with(query=None)) == COLLECTION
        assert request.headers["Authorization"] == "Bearer caller-token"
        assert request.headers["X-Caller"] == "owner"
    assert [(event.operation, event.api_call_id) for event in events] == [
        ("list_project_artifacts", "artifact-page")
    ]


@pytest.mark.asyncio
async def test_get_metadata(httpx_mock):
    httpx_mock.add_response(method="GET", url=ITEM, json=artifact())
    assert await call("get_project_artifact", IDENTITY) == artifact()


@pytest.mark.asyncio
@pytest.mark.parametrize("destination", [False, True])
async def test_download_streams_exact_bytes(httpx_mock, tmp_path, destination):
    data = BYTES * (90000 if destination else 1)
    path = tmp_path / "export.bin"
    httpx_mock.add_response(method="GET", url=ITEM, json=artifact(data))
    httpx_mock.add_response(
        method="GET",
        url=ITEM + "/contents",
        stream=IteratorStream([data[:3], data[3:]]),
    )
    args = {**IDENTITY, "destination": str(path)} if destination else IDENTITY
    result = await call("download_project_artifact", args)
    assert result["artifact"] == artifact(data)
    if destination:
        assert result["destination"] == str(path)
        assert result["content_base64"] is None
        assert path.read_bytes() == data
        assert list(tmp_path.iterdir()) == [path]
    else:
        assert result["destination"] is None
        assert base64.b64decode(result["content_base64"]) == data


@pytest.mark.asyncio
async def test_inline_download_limit_skips_contents_request(httpx_mock):
    httpx_mock.add_response(
        method="GET", url=ITEM, json=artifact(byte_size=256 * 1024 + 1)
    )
    with pytest.raises(ToolError, match="inline limit"):
        await mcp.call_tool("download_project_artifact", IDENTITY)
    assert len(httpx_mock.get_requests()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [b"short", BYTES[:-1] + b"x", BYTES + b"extra"])
async def test_invalid_stream_leaves_no_destination(httpx_mock, tmp_path, data):
    path = tmp_path / "new.bin"
    httpx_mock.add_response(method="GET", url=ITEM, json=artifact())
    httpx_mock.add_response(
        method="GET", url=ITEM + "/contents", stream=IteratorStream([data])
    )
    with pytest.raises(ToolError, match="size"):
        await mcp.call_tool(
            "download_project_artifact", {**IDENTITY, "destination": str(path)}
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("already_exists", [False, True])
async def test_download_never_replaces_existing_file(
    httpx_mock, tmp_path, already_exists
):
    path = tmp_path / "race.bin"
    if already_exists:
        path.write_bytes(b"original")
    else:
        httpx_mock.add_response(method="GET", url=ITEM, json=artifact())

        def contents(request):
            path.write_bytes(b"original")
            return httpx.Response(200, content=BYTES)

        httpx_mock.add_callback(contents, method="GET", url=ITEM + "/contents")
    with pytest.raises(ToolError, match="already exists"):
        await mcp.call_tool(
            "download_project_artifact", {**IDENTITY, "destination": str(path)}
        )
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.asyncio
async def test_publish_inline_and_workspace_files_in_one_request(httpx_mock, tmp_path):
    source = tmp_path / "local.bin"
    source.write_bytes(b"\x01\x00")
    created = [
        artifact(name="body", producer="user_upload", producer_version=None),
        artifact(
            source.read_bytes(),
            name="other.bin",
            producer="user_upload",
            producer_version=None,
        ),
    ]

    def publish(request):
        assert request.headers["Authorization"] == "Bearer caller-token"
        message = BytesParser(policy=policy.default).parsebytes(
            f"Content-Type: {request.headers['Content-Type']}\r\n\r\n".encode()
            + request.content
        )
        manifest, *files = message.iter_parts()
        assert manifest.get_param("name", header="Content-Disposition") == "body"
        assert manifest.get_content_type() == "application/json"
        payload = manifest.get_payload(decode=True)
        assert isinstance(payload, bytes)
        assert json.loads(payload) == {
            "artifacts": [
                {
                    "name": "body",
                    "kind": "test_report",
                    "content_type": "application/octet-stream",
                    "metadata": {"passed": True},
                },
                {
                    "name": "other.bin",
                    "kind": "test_report",
                    "content_type": "application/octet-stream",
                    "metadata": {},
                },
            ]
        }
        assert {
            part.get_filename(): part.get_payload(decode=True) for part in files
        } == {
            "body": BYTES,
            "other.bin": source.read_bytes(),
        }
        return httpx.Response(200, json=created)

    httpx_mock.add_callback(publish, method="POST", url=COLLECTION)
    result = await call(
        "create_project_artifacts",
        {
            **TARGET,
            "artifacts": [
                upload(name="body", metadata={"passed": True}),
                upload(name="other.bin", content_base64=None, source_path=str(source)),
            ],
        },
    )
    assert result == {"items": created}
    assert len(httpx_mock.get_requests()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("operation", "arguments", "message"),
    [
        ("list_project_artifacts", {**TARGET, "project_id": PROJECT}, "cloud:"),
        (
            "list_project_artifacts",
            {**TARGET, "project_id": "cloud:invalid"},
            "project UUID",
        ),
        ("list_project_artifacts", {"project_id": f"cloud:{PROJECT}"}, "version_id"),
        ("list_project_artifacts", {**TARGET, "limit": 101}, "limit"),
        ("get_project_artifact", {**IDENTITY, "version_id": "latest"}, "version_id"),
        (
            "download_project_artifact",
            {**IDENTITY, "artifact_id": "file.step"},
            "artifact_id",
        ),
        ("create_project_artifacts", {**TARGET, "artifacts": []}, "artifacts"),
        (
            "create_project_artifacts",
            {**TARGET, "artifacts": [upload()] * 33},
            "artifacts",
        ),
        (
            "create_project_artifacts",
            {**TARGET, "artifacts": [upload(producer="kcl_execution")]},
            "producer",
        ),
        (
            "create_project_artifacts",
            {**TARGET, "artifacts": [upload(name="../a")]},
            "filename",
        ),
        (
            "create_project_artifacts",
            {**TARGET, "artifacts": [upload(), upload()]},
            "unique",
        ),
        (
            "create_project_artifacts",
            {**TARGET, "artifacts": [upload(content_base64="?")]},
            "invalid base64",
        ),
        (
            "create_project_artifacts",
            {**TARGET, "artifacts": [upload(source_path="b.bin")]},
            "exactly one",
        ),
        (
            "create_project_artifacts",
            {**TARGET, "artifacts": [upload(metadata={"extra": "é" * 8192})]},
            "16 KiB",
        ),
    ],
)
async def test_invalid_arguments_do_not_contact_zoo(
    httpx_mock, operation, arguments, message
):
    with pytest.raises(ToolError, match=message):
        await mcp.call_tool(operation, arguments)
    assert not httpx_mock.get_requests()


@pytest.mark.asyncio
async def test_upload_combined_limits(httpx_mock, monkeypatch, tmp_path):
    part = upload(content_base64="YWI=")
    monkeypatch.setattr(project_artifacts, "_INLINE_BYTES", 3)
    with pytest.raises(ToolError, match="inline upload limit"):
        await mcp.call_tool(
            "create_project_artifacts",
            {**TARGET, "artifacts": [part, {**part, "name": "other"}]},
        )
    monkeypatch.setattr(project_artifacts, "_UPLOAD_BYTES", 3)
    source = tmp_path / "local.bin"
    source.write_bytes(b"xy")
    with pytest.raises(ToolError, match="64 MiB"):
        await mcp.call_tool(
            "create_project_artifacts",
            {
                **TARGET,
                "artifacts": [
                    part,
                    upload(name="other", content_base64=None, source_path=str(source)),
                ],
            },
        )
    assert not httpx_mock.get_requests()


@pytest.mark.asyncio
async def test_artifact_tools_require_caller_credentials(httpx_mock, monkeypatch):
    monkeypatch.setattr(
        client_config, "_local_config", ZooClientConfig("ambient-token")
    )
    with (
        use_client_config(ZooClientConfig("")),
        pytest.raises(ToolError, match="requires a token"),
    ):
        await mcp.call_tool("get_project_artifact", IDENTITY)
    assert not httpx_mock.get_requests()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [307, 401, 403, 404, 429])
async def test_get_errors_keep_credentials_on_configured_origin(httpx_mock, status):
    httpx_mock.add_response(
        status_code=status,
        method="GET",
        url=ITEM,
        headers={"Location": "https://elsewhere.example.test/"},
        json={"message": "caller-token"},
    )
    with pytest.raises(ToolError, match=f"HTTP {status}") as error:
        await mcp.call_tool("get_project_artifact", IDENTITY)
    assert "caller-token" not in str(error.value)
    assert len(httpx_mock.get_requests()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "server", "empty"])
async def test_uncertain_upload_is_never_retried(httpx_mock, failure):
    if failure == "timeout":
        httpx_mock.add_exception(
            httpx.ReadTimeout("lost response"), method="POST", url=COLLECTION
        )
    else:
        httpx_mock.add_response(
            status_code=500 if failure == "server" else 200,
            method="POST",
            url=COLLECTION,
        )
    with pytest.raises(
        ToolError, match="List artifacts for this version before retrying"
    ):
        await mcp.call_tool(
            "create_project_artifacts", {**TARGET, "artifacts": [upload()]}
        )
    assert len(httpx_mock.get_requests()) == 1
