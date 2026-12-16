import asyncio
import base64
import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import kcl
import pytest
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.types import CallToolResult, ImageContent, TextContent
from PIL import Image

from tests.test_execution_preflight import Outcome, Session
from zoo_mcp import ZooMCPException
from zoo_mcp.client_config import ZooClientConfig, use_client_config
from zoo_mcp.server import mcp
from zoo_mcp.zoo_tools import KclExportRequest, zoo_evaluate_kcl, zoo_export_kcl


class EvaluationSession(Session):
    export: AsyncMock
    export_sldprt: AsyncMock


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "removed", ["calculate_kcl_physical_properties", "calculate_bounding_box_kcl"]
)
async def test_measurements_use_evaluate_kcl(removed):
    names = {tool.name for tool in await mcp.list_tools()}
    assert "evaluate_kcl" in names and removed not in names
    with pytest.raises(ToolError, match=f"Unknown tool: {removed}"):
        await mcp.call_tool(removed, {})


@pytest.mark.asyncio
async def test_exports_use_evaluate_kcl():
    names = {tool.name for tool in await mcp.list_tools()}
    assert "evaluate_kcl" in names and "export_kcl" not in names
    with pytest.raises(ToolError, match="Unknown tool: export_kcl"):
        await mcp.call_tool("export_kcl", {})


@pytest.fixture
def bindings(monkeypatch):
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), color="red").save(buffer, format="JPEG")
    session = EvaluationSession(Outcome())
    session.snapshots = AsyncMock(
        side_effect=lambda _fmt, views, **_kwargs: [
            list(buffer.getvalue()) for _ in views
        ]
    )
    session.measure = AsyncMock(wraps=session.measure)
    session.close = AsyncMock(wraps=session.close)
    session.export = AsyncMock(
        side_effect=lambda fmt: [
            SimpleNamespace(
                name=f"model.{str(fmt).split('.')[-1].lower()}", contents=b"model"
            )
        ]
    )
    session.export_sldprt = AsyncMock(
        return_value=[SimpleNamespace(name="part.sldprt", contents=b"part")]
    )
    mock = AsyncMock(return_value=Outcome())
    opened = AsyncMock(return_value=session)
    monkeypatch.setattr(kcl, "mock_execute_code", mock)
    monkeypatch.setattr(kcl, "mock_execute", mock)
    monkeypatch.setattr(kcl, "new_kcl_session_code", opened)
    monkeypatch.setattr(kcl, "new_kcl_session", opened)
    with use_client_config(ZooClientConfig("test-token")):
        yield SimpleNamespace(session=session, mock=mock, opened=opened)


async def call(arguments):
    result = await mcp.call_tool("evaluate_kcl", arguments)
    assert isinstance(result, CallToolResult)
    assert result.structured_content is not None
    return result, result.structured_content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filename, options, expected",
    [
        ("part.igs", {"export_format": None}, kcl.FileExportFormat.Iges),
        ("part.IGES", {}, kcl.FileExportFormat.Iges),
        ("part.stp", {"export_format": "STEP"}, kcl.FileExportFormat.Step),
        (
            "part.IGS",
            {"export_format": kcl.FileExportFormat.Iges},
            kcl.FileExportFormat.Iges,
        ),
    ],
)
async def test_standalone_export_format(
    bindings, tmp_path, filename, options, expected
):
    output = tmp_path / filename
    result = await zoo_export_kcl(kcl_code="x = 1", export_path=output, **options)
    bindings.session.export.assert_awaited_once_with(expected)
    assert result == output
    assert output.read_bytes() == b"model"


@pytest.mark.asyncio
@pytest.mark.parametrize("requested", ["stl", kcl.FileExportFormat.Step])
async def test_standalone_export_rejects_mismatch_before_execution(
    bindings, tmp_path, requested
):
    output = tmp_path / "part.igs"
    output.write_bytes(b"keep")
    with pytest.raises(ZooMCPException, match="does not match"):
        await zoo_export_kcl(
            kcl_code="x = 1", export_path=output, export_format=requested
        )
    bindings.opened.assert_not_awaited()
    assert output.read_bytes() == b"keep"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_directory", [False, True])
async def test_standalone_temporary_export_defaults_to_step(
    bindings, tmp_path, monkeypatch, use_directory
):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    directory = tmp_path / "models.igs"
    directory.mkdir()
    output = await zoo_export_kcl(
        kcl_code="x = 1", export_path=directory if use_directory else None
    )
    bindings.session.export.assert_awaited_once_with(kcl.FileExportFormat.Step)
    assert output.parent == (directory if use_directory else tmp_path)
    assert output.suffix == ".step"
    assert output.read_bytes() == b"model"


@pytest.mark.asyncio
async def test_standalone_export_failure_preserves_destination(bindings, tmp_path):
    output = tmp_path / "part.igs"
    output.write_bytes(b"keep")
    bindings.session.export.side_effect = RuntimeError("export failed")
    with pytest.raises(RuntimeError, match="export failed"):
        await zoo_export_kcl(kcl_code="x = 1", export_path=output)
    assert output.read_bytes() == b"keep"


@pytest.mark.asyncio
async def test_all_outputs_share_execution_and_have_wire_safe_content(
    bindings, tmp_path
):
    response, result = await call(
        {
            "kcl_code": "x = 1",
            "snapshot_request": {"views": ["front", "right"]},
            "physical_properties_request": {"properties": ["volume", "surface_area"]},
            "exports": [
                {"format": fmt, "destination_dir": str(tmp_path / fmt)}
                for fmt in ("step", "stl", "iges")
            ],
        }
    )
    assert result["ok"]
    assert not response.is_error
    assert result["real_execution"]["status"] == "succeeded"
    assert result["inspection"]["physical_properties"]["volume"] == {
        "value": 12.5,
        "unit": "mm3",
    }
    assert result["inspection"]["completed_snapshot_views"] == ["front", "right"]
    assert "rendered_snapshot" not in result["inspection"]
    assert isinstance(response.content[0], TextContent)
    assert json.loads(response.content[0].text) == result
    assert isinstance(response.content[1], ImageContent)
    Image.open(io.BytesIO(base64.b64decode(response.content[1].data))).verify()
    for export in result["exports"]:
        assert export["status"] == "succeeded"
        assert Path(export["files"][0]).read_bytes() == b"model"
    bindings.mock.assert_awaited_once()
    bindings.opened.assert_awaited_once()
    bindings.session.snapshots.assert_awaited_once()
    bindings.session.measure.assert_awaited_once()
    assert bindings.session.export.await_count == 3
    bindings.session.export.assert_any_await(kcl.FileExportFormat.Iges)
    bindings.session.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_execution_only_does_not_inspect_or_export(bindings):
    _, result = await call({"kcl_code": "x = 1"})
    assert result["ok"]
    assert result["exports"] == []
    assert result["inspection"]["physical_analysis_status"] == "not_requested"
    assert result["inspection"]["rendered_snapshots_status"] == "not_requested"
    bindings.session.snapshots.assert_not_awaited()
    bindings.session.measure.assert_not_awaited()
    bindings.session.export.assert_not_awaited()
    bindings.session.close.assert_awaited_once()


@pytest.mark.asyncio
async def test_preflight_failure_has_no_hosted_work(bindings, tmp_path):
    bindings.mock.return_value = Outcome("error")
    response, result = await call(
        {
            "kcl_code": "x = 1",
            "exports": [{"format": "step", "destination_dir": str(tmp_path)}],
        }
    )
    assert response.is_error
    assert result["real_execution"]["status"] == "not_run"
    assert result["exports"][0]["status"] == "not_run"
    bindings.opened.assert_not_awaited()


@pytest.mark.asyncio
async def test_partial_outputs_do_not_retry_geometry(bindings, tmp_path):
    bindings.session.snapshots.side_effect = RuntimeError("render failed")
    bindings.session.measure.side_effect = RuntimeError("measure failed")
    bindings.session.export.side_effect = [
        [SimpleNamespace(name="part.step", contents=b"step")],
        RuntimeError("export failed"),
    ]
    response, result = await call(
        {
            "kcl_code": "x = 1",
            "snapshot_request": {},
            "physical_properties_request": {"properties": ["volume"]},
            "exports": [
                {"format": fmt, "destination_dir": str(tmp_path / fmt)}
                for fmt in ("step", "stl")
            ],
        }
    )
    assert result["ok"]
    assert response.is_error
    assert result["inspection"]["rendered_snapshots_status"] == "failed"
    assert result["inspection"]["physical_analysis_status"] == "failed"
    assert [e["status"] for e in result["exports"]] == ["succeeded", "failed"]
    assert Path(result["exports"][0]["files"][0]).read_bytes() == b"step"
    bindings.opened.assert_awaited_once()
    bindings.session.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_name", "request_data", "operation", "status", "errors", "key"),
    [
        (
            "snapshot_request",
            {},
            "snapshots",
            "rendered_snapshots_status",
            "snapshot_errors",
            "isometric",
        ),
        (
            "physical_properties_request",
            {"properties": ["volume"]},
            "measure",
            "physical_analysis_status",
            "physical_property_errors",
            "volume",
        ),
    ],
)
async def test_inspection_failure_reaches_the_mcp_client(
    bindings, request_name, request_data, operation, status, errors, key
):
    message = "The modeling engine could not complete this inspection."
    getattr(bindings.session, operation).side_effect = kcl.KclError(message)

    response, result = await call({"kcl_code": "x = 1", request_name: request_data})

    assert result["ok"]
    assert result["inspection"][status] == "failed"
    assert result["inspection"][errors][key] == message
    assert response.is_error


@pytest.mark.asyncio
async def test_export_only_failure_reaches_the_mcp_client(bindings, tmp_path):
    message = "The export failed. Contact Zoo support to get help."
    bindings.session.export.side_effect = kcl.KclError(message)

    response, result = await call(
        {
            "kcl_code": "x = 1",
            "exports": [{"format": "step", "destination_dir": str(tmp_path)}],
        }
    )

    assert result["ok"]
    assert result["exports"][0]["status"] == "failed"
    assert result["exports"][0]["error"] == message
    assert isinstance(response.content[0], TextContent)
    assert message in response.content[0].text
    assert response.is_error
    assert not list(tmp_path.iterdir())
    bindings.session.export.assert_awaited_once()
    bindings.session.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        None,
        "SolidWorks export is not enabled for this account. Contact Zoo support.",
    ],
)
async def test_solidworks_export_uses_the_native_binding(bindings, tmp_path, failure):
    if failure is not None:
        bindings.session.export_sldprt.side_effect = kcl.KclError(failure, False)

    response, result = await call(
        {
            "kcl_code": "x = 1",
            "exports": [{"format": "sldprt", "destination_dir": str(tmp_path)}],
        }
    )

    bindings.session.export_sldprt.assert_awaited_once_with()
    bindings.session.export.assert_not_awaited()
    export = result["exports"][0]
    if failure is None:
        assert not response.is_error
        assert export["status"] == "succeeded"
        assert Path(export["files"][0]).read_bytes() == b"part"
    else:
        assert response.is_error
        assert export["status"] == "failed"
        assert export["error"] == failure
        assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["snapshots", "measure", "export"])
async def test_cancellation_closes_session(bindings, tmp_path, stage):
    getattr(bindings.session, stage).side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await call(
            {
                "kcl_code": "x = 1",
                "snapshot_request": {},
                "physical_properties_request": {"properties": ["volume"]},
                "exports": [{"format": "step", "destination_dir": str(tmp_path)}],
            }
        )
    bindings.opened.assert_awaited_once()
    bindings.session.close.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [
        {"kcl_path": "/also.kcl"},
        {"snapshot_request": {"views": []}},
        {"snapshot_request": {"views": ["unknown"]}},
        {"snapshot_request": {"views": [{"up": [1, 2]}]}},
        {"snapshot_request": {"padding": -1}},
        {"physical_properties_request": {"properties": ["mass"]}},
        {
            "physical_properties_request": {
                "properties": ["surface_area"],
                "unit_area": "wrong",
            }
        },
        {
            "physical_properties_request": {
                "properties": ["volume"],
                "unit_volume": "wrong",
            }
        },
        {"exports": [{"format": "wrong", "destination_dir": "unused"}]},
    ],
)
async def test_invalid_requests_do_not_execute(bindings, extra):
    with pytest.raises(ToolError) as error:
        await call({"kcl_code": "x = 1", **extra})
    assert type(error.value) is ToolError
    bindings.opened.assert_not_awaited()
    bindings.mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_invalid_destination_fails_before_execution(bindings, tmp_path):
    destination = tmp_path / "file"
    destination.write_text("keep")
    with pytest.raises(ToolError):
        await call(
            {
                "kcl_code": "x = 1",
                "exports": [{"format": "step", "destination_dir": str(destination)}],
            }
        )
    bindings.opened.assert_not_awaited()
    assert destination.read_text() == "keep"


@pytest.mark.asyncio
async def test_multifile_export_keeps_relative_names(bindings, tmp_path):
    bundle = {
        "scene.gltf": b'{"buffers":[{"uri":"buffers/mesh.bin"}]}',
        "buffers/mesh.bin": b"buffer",
    }
    bindings.session.export.return_value = [
        SimpleNamespace(name=n, contents=c) for n, c in bundle.items()
    ]
    bindings.session.export.side_effect = None
    result = await zoo_evaluate_kcl(
        kcl_code="x = 1", exports=[KclExportRequest("gltf", str(tmp_path))]
    )
    assert result.exports[0].status == "succeeded"
    assert {
        str(Path(p).relative_to(tmp_path)): Path(p).read_bytes()
        for p in result.exports[0].files
    } == bundle


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name",
    [
        "../escape.step",
        "/absolute.step",
        "C:/drive.step",
        "nested/../../escape.step",
        "..\\escape.step",
        "",
        ".",
    ],
)
async def test_unsafe_export_names_do_not_write_any_bundle_files(
    bindings, tmp_path, name
):
    bindings.session.export.side_effect = None
    bindings.session.export.return_value = [
        SimpleNamespace(name="safe.step", contents=b"safe"),
        SimpleNamespace(name=name, contents=b"bad"),
    ]
    result = await zoo_evaluate_kcl(
        kcl_code="x = 1", exports=[KclExportRequest("step", str(tmp_path))]
    )
    assert result.ok
    assert result.exports[0].status == "failed"
    assert list(tmp_path.iterdir()) == []


@pytest.mark.asyncio
async def test_symlink_and_existing_file_are_not_overwritten(bindings, tmp_path):
    target = tmp_path / "original"
    target.write_bytes(b"keep")
    destination = tmp_path / "outputs"
    destination.mkdir()
    (destination / "model.step").symlink_to(target)
    for _ in range(2):
        result = await zoo_evaluate_kcl(
            kcl_code="x = 1", exports=[KclExportRequest("step", str(destination))]
        )
        assert result.exports[0].status == "failed"
        assert target.read_bytes() == b"keep"
        (destination / "model.step").unlink()
        (destination / "model.step").write_bytes(b"existing")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments, message",
    [
        ({}, "Provide exactly one of kcl_code or kcl_path"),
        (
            {"kcl_code": "x = 1", "kcl_path": "/also.kcl"},
            "Provide exactly one of kcl_code or kcl_path",
        ),
        (
            {
                "kcl_code": "x = 1",
                "physical_properties_request": {"properties": ["mass"]},
            },
            "density is required when requesting mass",
        ),
        (
            {
                "kcl_code": "x = 1",
                "physical_properties_request": {"properties": ["mass"], "density": 1},
            },
            "unit_density is required when requesting mass",
        ),
        (
            {
                "kcl_code": "x = 1",
                "snapshot_request": {"views": ["front"], "zoom": False},
            },
            "Named snapshot views require zoom-to-fit",
        ),
        (
            {
                "kcl_code": "x = 1",
                "snapshot_request": {
                    "views": [
                        {"up": [0, 0, 1], "vantage": [0, 0, 1], "center": [0, 0, 0]}
                    ]
                },
            },
            "Camera direction and up must be nonzero and nonparallel",
        ),
    ],
)
async def test_invalid_requests_expose_corrective_messages(
    bindings, arguments, message
):
    with pytest.raises(ToolError, match=message) as error:
        await mcp.call_tool("evaluate_kcl", arguments)
    assert type(error.value) is ToolError
    bindings.mock.assert_not_awaited()
    bindings.opened.assert_not_awaited()


@pytest.mark.asyncio
async def test_unexpected_errors_remain_masked(monkeypatch):
    monkeypatch.setattr(
        "zoo_mcp.server.zoo_evaluate_kcl",
        AsyncMock(side_effect=ValueError("internal failure details")),
    )
    with pytest.raises(UnexpectedToolError) as error:
        await mcp.call_tool("evaluate_kcl", {"kcl_code": "x = 1"})
    assert str(error.value) == "Error executing tool evaluate_kcl"


@pytest.mark.asyncio
async def test_captured_project_is_shared_with_export(bindings, tmp_path):
    source = tmp_path / "main.kcl"
    source.write_text("x = 1")
    result = await zoo_evaluate_kcl(
        kcl_path=source, exports=[KclExportRequest("step", str(tmp_path / "out"))]
    )
    assert result.ok
    assert bindings.mock.await_args.args[0] == bindings.opened.await_args.args[0]
    bindings.opened.assert_awaited_once()


@pytest.mark.asyncio
async def test_preview_callback_failure_preserves_execution_and_exports(
    bindings, tmp_path
):
    bindings.session.preview_export = AsyncMock()

    async def unavailable(export):
        await export(1024)
        raise RuntimeError("preview disconnected")

    result = await zoo_evaluate_kcl(
        kcl_code="x = 1",
        final_preview=unavailable,
        exports=[KclExportRequest("step", str(tmp_path))],
    )
    assert result.ok
    assert result.exports[0].status == "succeeded"
    bindings.opened.assert_awaited_once()
    bindings.session.preview_export.assert_awaited_once_with(1024)
