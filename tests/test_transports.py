"""Exercise the entry point through real stdio and HTTP MCP connections."""

import asyncio
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from mcp import Client, StdioServerParameters
from mcp.types import CallToolResult, TextContent

from zoo_mcp.server import mcp

# Keep these transport checks offline while using the real module entry point,
# tool registrations, and SDK lifespan/shutdown handling.
_SERVER = """
import runpy
from unittest.mock import AsyncMock
from zoo_mcp import server

server._init_kcl_indexes = AsyncMock()
runpy.run_module("zoo_mcp", run_name="__main__")
"""

_INDEX_RETRY_SERVER = (
    """
from unittest.mock import AsyncMock
from zoo_mcp import kcl_samples

kcl_samples._fetch_index_from_api = AsyncMock(side_effect=[
    RuntimeError("Temporary Aquarium outage"),
    kcl_samples.KCLSamples(manifest={
        "public-project": kcl_samples.SampleMetadata(
            title="Gear", description="A gear", multipleFiles=False
        ),
        "second-project": kcl_samples.SampleMetadata(
            title="Fan", description="A fan", multipleFiles=False
        ),
    }),
])
"""
    + _SERVER
)


async def _check_existing_tools(client: Client) -> None:
    assert client.instructions
    assert client.instructions == mcp.instructions
    tools = await client.list_tools()
    catalog = {tool.name: tool for tool in tools.tools}
    assert catalog.keys() == {tool.name for tool in await mcp.list_tools()}
    for tool in tools.tools:
        assert tool.title and tool.title.strip(), tool.name
        assert tool.annotations and tool.annotations.title == tool.title, tool.name

    schema = catalog["submit_job_execution"].input_schema
    submission = schema["properties"]["submission"]
    assert submission["type"] == "object"
    assert submission["$ref"] == "#/$defs/ExecutionSubmission"
    assert schema["$defs"]["ExecutionSubmission"]["type"] == submission["type"]

    for name in (
        "project_access",
        "project_read_file",
        "project_readdir",
        "project_mkdir",
        "project_rm",
        "project_write_file",
    ):
        description = catalog[name].description
        assert (
            description
            and "https://zoo.dev/docs/developer-tools/api/projects" in description
        ), name

    failed = await client.call_tool("format_kcl", {"kcl_code": "x ="})
    assert failed.is_error
    assert any(
        isinstance(part, TextContent) and "error formatting the KCL" in part.text
        for part in failed.content
    )

    preflight = await client.call_tool("mock_execute_kcl", {"kcl_code": "x ="})
    assert preflight.is_error
    assert preflight.structured_content is not None
    ok, message = preflight.structured_content["result"]
    assert ok is False
    assert "Failed to mock execute KCL code" in message

    for arguments in ({"query": "  "}, {"query": "Spur Gear", "max_results": -1}):
        invalid_search = await client.call_tool("search_kcl_samples", arguments)
        assert invalid_search.is_error
        assert invalid_search.structured_content is None

    with TemporaryDirectory() as directory:
        project = Path(directory)
        wrong_extension = project / "example.txt"
        wrong_extension.touch()
        for path, detail in (
            (project / "missing.kcl", "does not exist"),
            (wrong_extension, "is not a .kcl file"),
            (project, "does not contain a main.kcl file"),
        ):
            failed = await client.call_tool("mock_execute_kcl", {"kcl_path": str(path)})
            assert failed.is_error
            assert failed.structured_content is not None
            ok, message = failed.structured_content["result"]
            assert ok is False
            assert detail in message
            assert [
                part.text for part in failed.content if isinstance(part, TextContent)
            ] == ["false", message]

    result = await client.call_tool("format_kcl", {"kcl_code": "x=1"})
    assert isinstance(result, CallToolResult)
    assert not result.is_error
    assert any(
        isinstance(content, TextContent) and "x = 1" in content.text
        for content in result.content
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [[], ["--transport", "stdio"]])
async def test_stdio_default_and_explicit_transport(arguments):
    command = StdioServerParameters(
        command=sys.executable, args=["-c", _SERVER, *arguments]
    )
    async with asyncio.timeout(15), Client(command) as client:
        await _check_existing_tools(client)


@pytest.mark.asyncio
async def test_sample_fetch_failure_is_a_retryable_mcp_tool_error():
    command = StdioServerParameters(
        command=sys.executable, args=["-c", _INDEX_RETRY_SERVER]
    )
    async with asyncio.timeout(15), Client(command) as client:
        failed = await client.call_tool("list_kcl_samples", {})
        assert failed.is_error
        assert any(
            isinstance(content, TextContent)
            and "Temporary Aquarium outage" in content.text
            for content in failed.content
        )
        recovered = await client.call_tool("list_kcl_samples", {"limit": 1})
        assert not recovered.is_error
        assert recovered.structured_content is not None
        assert recovered.structured_content["result"][0]["name"] == "public-project"
        token = recovered.structured_content["next_page"]
        assert token
        last = await client.call_tool("list_kcl_samples", {"page_token": token})
        assert not last.is_error
        assert last.structured_content is not None
        assert last.structured_content["result"][0]["name"] == "second-project"
        assert last.structured_content["next_page"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "legacy"])
async def test_streamable_http_serves_existing_tools(unused_tcp_port, mode):
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        _SERVER,
        "--transport",
        "streamable-http",
        "--host",
        "127.0.0.1",
        "--port",
        str(unused_tcp_port),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(15):
            while True:
                if process.returncode is not None:
                    _, stderr = await process.communicate()
                    pytest.fail(f"HTTP server exited: {stderr.decode()}")
                try:
                    _, writer = await asyncio.open_connection(
                        "127.0.0.1", unused_tcp_port
                    )
                except OSError:
                    await asyncio.sleep(0.05)
                else:
                    writer.close()
                    await writer.wait_closed()
                    break
            async with Client(
                f"http://127.0.0.1:{unused_tcp_port}/mcp", mode=mode
            ) as client:
                await _check_existing_tools(client)
    finally:
        if process.returncode is None:
            process.terminate()
        try:
            await asyncio.wait_for(process.communicate(), 5)
        except TimeoutError:
            process.kill()
            await process.communicate()
            pytest.fail("HTTP server did not shut down after termination")
