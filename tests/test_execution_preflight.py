import asyncio
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import kcl
import pytest
from mcp.types import CallToolResult

from zoo_mcp import ZooMCPTimeoutError, zoo_tools
from zoo_mcp.client_config import ZooClientConfig, use_client_config
from zoo_mcp.server import mcp


@dataclass
class Issue:
    severity: str

    def message(self):
        return "PRIVATE_CUSTOMER_CONTENT"

    def is_fatal(self):
        return self.severity == "fatal"

    def is_err(self):
        return self.severity in ("error", "fatal")

    def is_warning(self):
        return self.severity == "warning"


class Outcome:
    def __init__(self, *severities: str):
        self.severities = severities

    def issues(self):
        return [Issue(severity) for severity in self.severities]

    def report(self, issue):
        return f"{issue.severity}: PRIVATE_CUSTOMER_CONTENT"

    def sketch_constraint_report(self):
        return ConstraintReport()


class ConstraintReport:
    def __init__(self):
        self.fully_constrained = []
        self.under_constrained = []
        self.over_constrained = []
        self.errors = []
        self.warnings = []
        self.execution_errors = []
        self.execution_fatals = []
        self.is_complete = True
        self.kcl_error = None


class VolumeResponse:
    def get_volume(self):
        return 12.5

    def get_surface_area(self):
        return 42.0


class Session:
    def __init__(self, outcome, calls=None):
        self.outcome = outcome
        self.api_call_id = "backend-session"
        self.websocket_upgrade_request_id = "upgrade-request"
        self.calls = calls if calls is not None else []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        await self.close()

    async def close(self):
        self.calls.append("close")

    async def snapshots(self, *_args, zoom):
        self.calls.append(f"snapshot:{zoom}")
        return [b"jpeg"]

    async def measure(self, _request):
        self.calls.append("measure")
        return VolumeResponse()


@pytest.fixture(params=["local", "session", "project"])
def execution_route(request):
    return request.param


@pytest.fixture(params=["code", "file", "directory"])
def execution_input(request, tmp_path):
    if request.param == "code":
        return {"kcl_code": "x = 1"}
    project = tmp_path / "project"
    project.mkdir()
    entrypoint = project / ("part.kcl" if request.param == "file" else "main.kcl")
    entrypoint.write_text("import x from 'library.kcl'\ny = x\n")
    (project / "library.kcl").write_text("export x = 1\n")
    (project / "project.toml").write_text("[settings]\n")
    return {"kcl_path": str(entrypoint if request.param == "file" else project)}


async def execute(route: str, arguments: dict[str, Any]):
    if route == "project":
        return await zoo_tools.zoo_exec_kcl_project(
            session_id="session-id", **arguments
        )
    return await zoo_tools.zoo_execute_kcl(
        session_id="session-id" if route == "session" else None, **arguments
    )


def mock_session_binding(monkeypatch, name, execute):
    async def open_session(value, **kwargs):
        return Session(await execute(value))

    monkeypatch.setattr(kcl, name, open_session)


def mock_bindings(monkeypatch, mock, real):
    monkeypatch.setattr(kcl, "mock_execute_code", mock)
    monkeypatch.setattr(kcl, "mock_execute", mock)
    mock_session_binding(monkeypatch, "new_kcl_session_code", real)
    mock_session_binding(monkeypatch, "new_kcl_session", real)


@pytest.mark.asyncio
async def test_requested_outputs_reuse_one_real_execution_session(monkeypatch):
    calls: list[str] = []

    class SessionOutcome(Outcome):
        def sketch_constraint_report(self):
            calls.append("constraints")
            return ConstraintReport()

    mock = AsyncMock(return_value=Outcome())
    session = Session(SessionOutcome(), calls)
    open_session = AsyncMock(return_value=session)
    old_execute = AsyncMock(side_effect=AssertionError("must use one KCL session"))
    monkeypatch.setattr(kcl, "mock_execute_code", mock)
    monkeypatch.setattr(kcl, "new_kcl_session_code", open_session)
    monkeypatch.setattr(kcl, "execute_code", old_execute)
    monkeypatch.setattr(zoo_tools, "resize_image", lambda image, _dimension: image)
    monkeypatch.setattr(zoo_tools, "create_image_collage", lambda images: b"collage")
    camera = zoo_tools.CameraView.to_kcl_camera(
        {"up": [0, 0, 1], "vantage": [150, -150, 120], "center": [10, 0, 0]}
    )
    snapshot_options = MagicMock(wraps=kcl.SnapshotOptions)
    monkeypatch.setattr(kcl, "SnapshotOptions", snapshot_options)

    config = ZooClientConfig(
        "synthetic-session-token",
        "https://api.example",
        headers={"X-Request-Source": "execution-preflight"},
    )
    with (
        use_client_config(config),
        zoo_tools.capture_execution_stage_events() as stages,
        zoo_tools.capture_execution_stage_events(propagate=True) as inner,
    ):
        result = await zoo_tools.zoo_execute_kcl(
            kcl_code="x = 1",
            snapshot_request=zoo_tools.KclSnapshotRequest(("front", camera)),
            physical_properties_request=zoo_tools.KclPhysicalPropertiesRequest(
                ("volume", "surface_area")
            ),
        )

    assert result.ok
    assert stages == inner
    steps = stages[-1].steps
    assert [step.name for step in steps] == [
        "kcl_session",
        "sketch_constraints",
        "snapshots",
        "snapshot_batch",
        "snapshot_batch",
        "physical_analysis",
        "session_close",
    ]
    assert all(
        step.outcome == "succeeded" and step.elapsed_seconds >= 0 for step in steps
    )
    assert [step.views for step in steps if step.views] == [("front",), ("custom_2",)]
    assert calls == [
        "constraints",
        "snapshot:True",
        "snapshot:False",
        "measure",
        "close",
    ]
    mock.assert_awaited_once()
    assert snapshot_options.call_args_list[1].kwargs["camera"] is camera
    open_session.assert_awaited_once_with(
        "x = 1",
        geometry_only=True,
        highlight_edges=False,
        video_res_width=1024,
        video_res_height=1024,
        token=config.token,
        base_url=config.base_url,
        headers=config.headers,
    )
    old_execute.assert_not_awaited()
    assert result.inspection.sketch_constraints_status == "succeeded"
    assert result.inspection.rendered_snapshots_status == "succeeded"
    assert result.inspection.rendered_snapshot == b"collage"
    assert result.inspection.completed_snapshot_views == ["front", "custom_2"]
    assert result.inspection.physical_analysis_status == "succeeded"
    assert result.inspection.physical_properties == {
        "volume": {"value": 12.5, "unit": "mm3"},
        "surface_area": {"value": 42.0, "unit": "mm2"},
    }


def _snapshot_positions(created, requested):
    positions = {id(options): index for index, options in enumerate(created)}
    return [positions[id(options)] for options in requested]


@pytest.fixture
def snapshot_capture(monkeypatch):
    created = []
    snapshot_options = kcl.SnapshotOptions

    def record_options(*, camera, padding):
        options = snapshot_options(camera=camera, padding=padding)
        created.append(options)
        return options

    async def render(image_format, options, *, zoom):
        assert image_format == kcl.ImageFormat.Jpeg
        return [
            f"image:{index}".encode() for index in _snapshot_positions(created, options)
        ]

    session = Session(Outcome())
    session.snapshots = AsyncMock(side_effect=render)
    monkeypatch.setattr(kcl, "SnapshotOptions", record_options)
    monkeypatch.setattr(zoo_tools, "resize_image", lambda image, _dimension: image)
    monkeypatch.setattr(
        zoo_tools, "create_image_collage", lambda images: b"|".join(images)
    )
    return session, created


def _snapshot_views(mode):
    camera = zoo_tools.CameraView.to_kcl_camera(
        {"up": [0, 0, 1], "vantage": [150, -150, 120], "center": [10, 0, 0]}
    )
    if mode == "named":
        return ("front", "right", "top", "left")
    if mode == "custom":
        return (camera,) * 4
    return ("front", camera, "right", camera)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "zoom", "expected_zoom"),
    [("named", None, True), ("custom", None, False), ("mixed", True, True)],
)
async def test_compatible_snapshot_views_share_one_call(
    snapshot_capture, mode, zoom, expected_zoom
):
    session, created = snapshot_capture
    views = _snapshot_views(mode)
    inspection = zoo_tools.KclExecutionInspection()

    await zoo_tools._collect_session_snapshots(
        cast(Any, session),
        zoo_tools.KclSnapshotRequest(views, zoom=zoom),
        inspection,
        [],
    )

    session.snapshots.assert_awaited_once()
    call = session.snapshots.await_args
    assert _snapshot_positions(created, call.args[1]) == [0, 1, 2, 3]
    assert call.kwargs["zoom"] is expected_zoom
    assert inspection.rendered_snapshots_status == "succeeded"
    assert inspection.rendered_snapshot == b"image:0|image:1|image:2|image:3"
    assert inspection.completed_snapshot_views == [
        view if isinstance(view, str) else f"custom_{index + 1}"
        for index, view in enumerate(views)
    ]
    assert inspection.snapshot_errors == {}


@pytest.mark.asyncio
async def test_mixed_snapshot_batches_preserve_zoom_and_request_order(snapshot_capture):
    session, created = snapshot_capture
    inspection = zoo_tools.KclExecutionInspection()

    await zoo_tools._collect_session_snapshots(
        cast(Any, session),
        zoo_tools.KclSnapshotRequest(_snapshot_views("mixed")),
        inspection,
        [],
    )

    calls = session.snapshots.await_args_list
    assert [_snapshot_positions(created, call.args[1]) for call in calls] == [
        [0, 2],
        [1, 3],
    ]
    assert [call.kwargs["zoom"] for call in calls] == [True, False]
    assert inspection.rendered_snapshot == b"image:0|image:1|image:2|image:3"
    assert inspection.completed_snapshot_views == [
        "front",
        "custom_2",
        "right",
        "custom_4",
    ]
    assert inspection.rendered_snapshots_status == "succeeded"


@pytest.mark.asyncio
@pytest.mark.parametrize("batch_failure", ["exception", "wrong_count"])
@pytest.mark.parametrize("failed_views", [(), (1,), (0, 1, 2, 3)])
async def test_failed_snapshot_batch_isolates_individual_results(
    snapshot_capture, batch_failure, failed_views, monkeypatch
):
    session, created = snapshot_capture
    views = _snapshot_views("named")
    inspection = zoo_tools.KclExecutionInspection()

    clock = [0]
    monkeypatch.setattr(zoo_tools, "monotonic", lambda: clock[0])

    async def render(_format, options, *, zoom):
        clock[0] += 1
        indices = _snapshot_positions(created, options)
        if len(indices) > 1:
            if batch_failure == "exception":
                raise RuntimeError("batch failed")
            return [b"incomplete batch"]
        index = indices[0]
        if index in failed_views:
            raise RuntimeError(f"view {index} failed")
        return [f"image:{index}".encode()]

    session.snapshots.side_effect = render
    steps = []
    await zoo_tools._collect_session_snapshots(
        cast(Any, session), zoo_tools.KclSnapshotRequest(views), inspection, steps
    )
    assert [step.elapsed_seconds for step in steps] == [1] * 5
    assert [(step.views, step.outcome) for step in steps] == [
        (views, "failed"),
        *[
            ((view,), "failed" if i in failed_views else "succeeded")
            for i, view in enumerate(views)
        ],
    ]

    assert [
        _snapshot_positions(created, call.args[1])
        for call in session.snapshots.await_args_list
    ] == [[0, 1, 2, 3], [0], [1], [2], [3]]
    completed = [index for index in range(4) if index not in failed_views]
    assert inspection.completed_snapshot_views == [views[index] for index in completed]
    assert inspection.snapshot_errors == {
        views[index]: f"view {index} failed" for index in failed_views
    }
    assert inspection.rendered_snapshot == (
        b"|".join(f"image:{index}".encode() for index in completed)
        if completed
        else None
    )
    assert inspection.rendered_snapshots_status == (
        "succeeded" if not failed_views else "partial" if completed else "failed"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_result", [False, True])
async def test_failed_single_snapshot_is_not_retried(snapshot_capture, empty_result):
    session, _created = snapshot_capture
    session.snapshots.side_effect = (
        None if empty_result else RuntimeError("view failed")
    )
    session.snapshots.return_value = []
    inspection = zoo_tools.KclExecutionInspection()

    await zoo_tools._collect_session_snapshots(
        cast(Any, session), zoo_tools.KclSnapshotRequest(("front",)), inspection, []
    )

    session.snapshots.assert_awaited_once()
    assert inspection.snapshot_errors == {
        "front": "snapshot returned no image" if empty_result else "view failed"
    }
    assert inspection.completed_snapshot_views == []
    assert inspection.rendered_snapshots_status == "failed"


@pytest.mark.asyncio
@pytest.mark.parametrize(("seconds", "status"), [(160, "partial"), (301, "failed")])
async def test_snapshot_batches_share_deadline(
    monkeypatch, snapshot_capture, seconds, status
):
    session, _ = snapshot_capture
    loop = asyncio.get_running_loop()
    now = loop.time
    monkeypatch.setattr(
        loop, "time", lambda: now() + seconds * session.snapshots.await_count
    )

    async def render(_format, options, *, zoom):
        await asyncio.sleep(0.01)
        return [b"jpeg"] * len(options)

    session.snapshots.side_effect = render
    monkeypatch.setattr(zoo_tools, "_open_kcl_session", AsyncMock(return_value=session))
    result = await zoo_tools.zoo_evaluate_kcl(
        kcl_code="x = 1",
        snapshot_request=zoo_tools.KclSnapshotRequest(_snapshot_views("mixed")),
    )

    assert result.ok
    assert session.calls == ["close"]
    assert session.snapshots.await_count == (2 if status == "partial" else 1)
    assert result.inspection.rendered_snapshots_status == status
    assert result.inspection.rendered_snapshot == (
        b"jpeg|jpeg" if status == "partial" else None
    )
    assert "300s" in result.inspection.snapshot_errors["timeout"]


@pytest.mark.asyncio
async def test_cancelled_snapshot_batch_does_not_retry_views(snapshot_capture):
    session, _created = snapshot_capture
    session.snapshots.side_effect = asyncio.CancelledError()

    steps = []
    with pytest.raises(asyncio.CancelledError):
        await zoo_tools._collect_session_snapshots(
            cast(Any, session),
            zoo_tools.KclSnapshotRequest(_snapshot_views("named")),
            zoo_tools.KclExecutionInspection(),
            steps,
        )

    assert steps[0].outcome == "cancelled"
    session.snapshots.assert_awaited_once()


@pytest.mark.asyncio
async def test_snapshot_panic_preserves_stage_timings(monkeypatch, snapshot_capture):
    session, _created = snapshot_capture
    panic = kcl.PanicException("PRIVATE_CUSTOMER_CONTENT")
    clock = [0.0]

    async def panic_during_snapshot(*args, **kwargs):
        clock[0] += 7
        raise panic

    session.snapshots.side_effect = panic_during_snapshot
    monkeypatch.setattr(zoo_tools, "monotonic", lambda: clock[0])
    monkeypatch.setattr(kcl, "mock_execute_code", AsyncMock(return_value=Outcome()))
    monkeypatch.setattr(kcl, "new_kcl_session_code", AsyncMock(return_value=session))
    with (
        use_client_config(ZooClientConfig("synthetic-session-token")),
        zoo_tools.capture_execution_stage_events() as events,
        pytest.raises(kcl.PanicException) as raised,
    ):
        await zoo_tools.zoo_evaluate_kcl(
            kcl_code="x = 1",
            snapshot_request=zoo_tools.KclSnapshotRequest(("front", "top")),
        )

    assert raised.value is panic
    session.snapshots.assert_awaited_once()
    assert session.calls == ["close"]
    assert "PRIVATE_CUSTOMER_CONTENT" not in repr(events)
    mock, real = events
    assert mock.outcome == "succeeded"
    assert (real.stage, real.outcome, real.error_family) == (
        "real_execution",
        "failed",
        "PanicException",
    )
    assert real.elapsed_seconds == 7
    assert [(s.name, s.outcome, s.elapsed_seconds) for s in real.steps] == [
        ("kcl_session", "succeeded", 0),
        ("sketch_constraints", "succeeded", 0),
        ("snapshots", "failed", 7),
        ("snapshot_batch", "failed", 7),
        ("session_close", "succeeded", 0),
    ]


@pytest.mark.asyncio
async def test_preflight_panic_records_skipped_execution(monkeypatch):
    mock = AsyncMock(side_effect=kcl.PanicException("mock panic"))
    real = AsyncMock()
    mock_bindings(monkeypatch, mock, real)
    with (
        zoo_tools.capture_execution_stage_events() as events,
        pytest.raises(kcl.PanicException),
    ):
        await zoo_tools.zoo_execute_kcl(kcl_code="x = 1")

    real.assert_not_awaited()
    assert [(e.stage, e.outcome, e.attempts) for e in events] == [
        ("mock_preflight", "failed", 1),
        ("real_execution", "not_run", 0),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("severity", "expected_ok", "expected_calls"),
    [
        ("warning", True, ["snapshot:True", "measure", "close"]),
        ("error", False, ["close"]),
    ],
)
async def test_real_diagnostics_gate_requested_outputs(
    monkeypatch, severity, expected_ok, expected_calls
):
    calls: list[str] = []

    monkeypatch.setattr(kcl, "mock_execute_code", AsyncMock(return_value=Outcome()))
    monkeypatch.setattr(
        kcl,
        "new_kcl_session_code",
        AsyncMock(return_value=Session(Outcome(severity), calls)),
    )
    monkeypatch.setattr(zoo_tools, "resize_image", lambda image, _dimension: image)

    result = await zoo_tools.zoo_execute_kcl(
        kcl_code="x = 1",
        snapshot_request=zoo_tools.KclSnapshotRequest(("front",)),
        physical_properties_request=zoo_tools.KclPhysicalPropertiesRequest(("volume",)),
    )

    assert result.ok is expected_ok
    assert result.real_execution.status == ("succeeded" if expected_ok else "failed")
    assert result.real_execution.error_family == (
        None if expected_ok else "CompilationIssue"
    )
    expected_output_status = "succeeded" if expected_ok else "not_run"
    assert result.inspection.rendered_snapshots_status == expected_output_status
    assert result.inspection.physical_analysis_status == expected_output_status
    assert calls == expected_calls


@pytest.mark.asyncio
async def test_snapshot_postprocessing_failure_preserves_execution_success(monkeypatch):
    def fail_resize(_image, _dimension):
        raise ValueError("resize failed")

    monkeypatch.setattr(kcl, "mock_execute_code", AsyncMock(return_value=Outcome()))
    monkeypatch.setattr(
        kcl,
        "new_kcl_session_code",
        AsyncMock(return_value=Session(Outcome())),
    )
    monkeypatch.setattr(zoo_tools, "resize_image", fail_resize)

    result = await zoo_tools.zoo_execute_kcl(
        kcl_code="x = 1",
        snapshot_request=zoo_tools.KclSnapshotRequest(("front",)),
    )

    assert result.ok
    assert result.real_execution.status == "succeeded"
    assert result.inspection.rendered_snapshots_status == "failed"
    assert result.inspection.rendered_snapshot is None
    assert result.inspection.completed_snapshot_views == ["front"]
    assert result.inspection.snapshot_errors == {"post_processing": "resize failed"}


@pytest.mark.asyncio
async def test_real_execution_error_returns_partial_constraints(monkeypatch):
    class PartialReport(ConstraintReport):
        def __init__(self):
            super().__init__()
            self.is_complete = False

    class ExecutionError(Exception):
        sketch_constraint_report = PartialReport()

        def is_retryable(self):
            return False

    monkeypatch.setattr(kcl, "mock_execute_code", AsyncMock(return_value=Outcome()))
    monkeypatch.setattr(
        kcl,
        "new_kcl_session_code",
        AsyncMock(side_effect=ExecutionError("bad KCL")),
    )

    result = await zoo_tools.zoo_execute_kcl(
        kcl_code="x = 1",
        snapshot_request=zoo_tools.KclSnapshotRequest(("front",)),
    )

    assert not result.ok
    assert result.real_execution.status == "failed"
    assert result.inspection.sketch_constraints_status == "partial"
    assert result.inspection.sketch_constraints is not None
    assert result.inspection.sketch_constraints["kcl_executes_successfully"] is False
    assert result.inspection.rendered_snapshots_status == "not_run"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["error", "fatal", "thrown"])
async def test_mock_failure_returns_before_waiting_for_real_execution(
    monkeypatch,
    execution_route,
    execution_input,
    failure,
):
    """Even an indefinitely stalled real execution must not delay mock failure."""

    async def never_finishes(*args, **kwargs):
        await asyncio.Event().wait()

    real = AsyncMock(side_effect=never_finishes)
    mock = AsyncMock(
        side_effect=ValueError("mock aborted") if failure == "thrown" else None,
        return_value=Outcome(failure),
    )
    mock_bindings(monkeypatch, mock, real)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", real)
    transport = AsyncMock(side_effect=never_finishes)
    monkeypatch.setattr(zoo_tools, "_exec_kcl_project", transport)
    websocket = MagicMock(side_effect=AssertionError("must not acquire session"))
    monkeypatch.setattr(zoo_tools, "_modeling_websocket", websocket)

    result = await asyncio.wait_for(
        execute(execution_route, execution_input), timeout=1
    )

    assert not result.ok
    assert result.mock_preflight.status == "failed"
    assert result.real_execution.status == "not_run"
    mock.assert_awaited_once()
    real.assert_not_called()
    real.assert_not_awaited()
    transport.assert_not_called()
    websocket.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("warning", [False, True])
@pytest.mark.parametrize("real_failure", [False, True])
async def test_preflight_order_counts_and_separate_outcomes(
    monkeypatch,
    execution_route,
    execution_input,
    warning,
    real_failure,
):
    calls = []

    async def preflight(*args):
        calls.append("mock")
        return Outcome(*(["warning"] if warning else []))

    async def run(*args):
        calls.append("real")
        if real_failure:
            raise ValueError("engine rejected execution")
        return Outcome() if execution_route == "local" else Path("artifact.json")

    mock = AsyncMock(side_effect=preflight)
    real = AsyncMock(side_effect=run)
    mock_bindings(monkeypatch, mock, real)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", real)

    with zoo_tools.capture_execution_stage_events() as events:
        result = await execute(execution_route, execution_input)

    assert calls == ["mock", "real"]
    mock.assert_awaited_once()
    real.assert_awaited_once()
    assert result.ok is not real_failure
    assert result.mock_preflight.status == "succeeded"
    assert bool(result.mock_preflight.diagnostics.get("warning")) is warning
    assert result.real_execution.status == ("failed" if real_failure else "succeeded")
    assert result.real_execution.diagnostics == (
        {"error": ["engine rejected execution"]} if real_failure else {}
    )
    assert [event.stage for event in events] == ["mock_preflight", "real_execution"]
    assert [event.attempts for event in events] == [1, 1]
    if execution_route != "local" and not real_failure:
        assert result.path_artifact_graph == Path("artifact.json")
        assert (
            "Real-execution diagnostics are not reported"
            in result.real_execution.message
        )


@pytest.mark.asyncio
async def test_real_execution_cannot_start_while_preflight_is_pending(
    monkeypatch,
    execution_route,
):
    entered, release = asyncio.Event(), asyncio.Event()

    async def preflight(*args):
        entered.set()
        await release.wait()
        return Outcome()

    mock = AsyncMock(side_effect=preflight)
    real = AsyncMock(
        return_value=Outcome() if execution_route == "local" else Path("graph.json")
    )
    mock_bindings(monkeypatch, mock, real)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", real)
    task = asyncio.create_task(execute(execution_route, {"kcl_code": "x = 1"}))
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        real.assert_not_called()
    finally:
        release.set()
        await asyncio.wait_for(task, timeout=1)
    mock.assert_awaited_once()
    real.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["main.kcl", "part.kcl"])
async def test_both_stages_use_captured_project_after_original_files_change(
    monkeypatch,
    tmp_path,
    execution_route,
    entrypoint,
):
    project = tmp_path / "project"
    project.mkdir()
    original = {
        entrypoint: b"import x from 'library.kcl'\nimport 'assets/model.stl' as model\ny = x\n",
        "library.kcl": b"export x = 1\n",
        "project.toml": b"[settings]\n",
        "assets/model.stl": b"\x00\xff",
    }
    for name, contents in original.items():
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    captured = []

    async def preflight(path):
        captured.append(Path(path))
        assert Path(path).name == entrypoint
        assert Path(path).parent != project
        for name, contents in original.items():
            assert (Path(path).parent / name).read_bytes() == contents
            (project / name).write_bytes(b"changed after capture")
        return Outcome()

    async def local(path):
        assert Path(path) == captured[0]
        for name, contents in original.items():
            assert (Path(path).parent / name).read_bytes() == contents
        return Outcome()

    async def remote(session_id, actual_entrypoint, files):
        assert session_id == "session-id"
        assert actual_entrypoint == entrypoint
        assert {file["path"]: bytes(file["contents"]) for file in files} == original
        return Path("artifact.json")

    mock = AsyncMock(side_effect=preflight)
    real = AsyncMock(side_effect=local)
    mock_bindings(monkeypatch, mock, real)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", remote)
    result = await execute(
        execution_route,
        {
            "kcl_path": str(
                project if entrypoint == "main.kcl" else project / entrypoint
            )
        },
    )
    assert result.ok
    assert not captured[0].parent.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("exhausted", [False, True])
async def test_transient_retries_reuse_preflight_and_captured_input(
    monkeypatch,
    tmp_path,
    exhausted,
):
    source = tmp_path / "main.kcl"
    source.write_text("x = 1")
    calls = []
    captured = []

    async def preflight(path):
        calls.append("mock")
        captured.append(path)
        return Outcome("warning")

    async def run(path):
        calls.append("real")
        assert path == captured[0]
        assert Path(path).read_text() == "x = 1"
        source.write_text("changed")
        if exhausted or calls.count("real") == 1:
            raise kcl.KclError("KCL EngineHangup error", True)
        return Outcome()

    mock_bindings(
        monkeypatch, AsyncMock(side_effect=preflight), AsyncMock(side_effect=run)
    )
    monkeypatch.setattr(zoo_tools, "_execution_retry_delay", lambda attempt: 0)
    with (
        zoo_tools.capture_execution_retry_events() as retries,
        zoo_tools.capture_execution_stage_events() as stages,
    ):
        result = await zoo_tools.zoo_execute_kcl(kcl_path=source)
    attempts = zoo_tools.MAX_EXECUTION_ATTEMPTS if exhausted else 2
    assert calls == ["mock"] + ["real"] * attempts
    assert len(retries) == attempts
    assert [stage.attempts for stage in stages] == [1, attempts]
    assert result.ok is not exhausted
    assert result.mock_preflight.diagnostics["warning"]
    assert not Path(captured[0]).parent.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["mock", "real"])
@pytest.mark.parametrize("propagate", [False, True])
async def test_cancellation_cleans_up_captured_project(
    monkeypatch, tmp_path, phase, propagate
):
    source = tmp_path / "main.kcl"
    source.write_text("x = 1")
    entered = asyncio.Event()
    captured = []

    async def wait(path):
        captured.append(Path(path))
        entered.set()
        await asyncio.Event().wait()

    mock = (
        AsyncMock(side_effect=wait)
        if phase == "mock"
        else AsyncMock(return_value=Outcome())
    )
    real = AsyncMock(side_effect=wait)
    mock_bindings(monkeypatch, mock, real)
    with zoo_tools.capture_execution_stage_events() as outer:
        with zoo_tools.capture_execution_stage_events(propagate=propagate) as events:
            task = asyncio.create_task(zoo_tools.zoo_execute_kcl(kcl_path=source))
        # The task retains the inner capture after its caller leaves that scope.
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
    assert not captured[0].parent.exists()
    assert events[-1].outcome == "cancelled"
    assert outer == (events if propagate else [])
    if phase == "mock":
        real.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [None, "mock", "real"])
async def test_stage_telemetry_times_each_phase_without_contents(
    monkeypatch, caplog, failure
):
    clock = [100.0]
    monkeypatch.setattr(zoo_tools, "monotonic", lambda: clock[0])

    async def preflight(code):
        clock[0] += 2
        if failure == "mock":
            raise ValueError("PRIVATE_CUSTOMER_CONTENT")
        return Outcome("warning")

    async def run(code):
        clock[0] += 7
        if failure == "real":
            raise ValueError("PRIVATE_CUSTOMER_CONTENT")
        return Outcome()

    mock_bindings(
        monkeypatch, AsyncMock(side_effect=preflight), AsyncMock(side_effect=run)
    )
    with (
        zoo_tools.capture_execution_stage_events() as events,
        caplog.at_level("INFO", logger="zoo_mcp"),
    ):
        result = await zoo_tools.zoo_execute_kcl(kcl_code="PRIVATE_CUSTOMER_CONTENT")
    assert [event.elapsed_seconds for event in events] == [
        2,
        0 if failure == "mock" else 7,
    ]
    assert events[0].outcome == ("failed" if failure == "mock" else "succeeded")
    assert (
        events[1].outcome
        == {None: "succeeded", "mock": "not_run", "real": "failed"}[failure]
    )
    if failure != "mock":
        assert events[1].steps[0].elapsed_seconds == 7
    assert all(event.operation == "execute_kcl" for event in events)
    assert "PRIVATE_CUSTOMER_CONTENT" not in repr(events) + caplog.text
    assert "PRIVATE_CUSTOMER_CONTENT" in repr(result.mock_preflight)


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["x = (", "x = undefined_variable"])
async def test_actual_mock_parse_and_semantic_failures_block_real_execution(
    monkeypatch,
    execution_route,
    code,
):
    real = AsyncMock(side_effect=AssertionError("must not execute"))
    mock_session_binding(monkeypatch, "new_kcl_session_code", real)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", real)
    result = await asyncio.wait_for(
        execute(execution_route, {"kcl_code": code}), timeout=2
    )
    assert not result.ok
    assert result.mock_preflight.status == "failed"
    assert result.real_execution.status == "not_run"
    real.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("blocking", [False, True])
@pytest.mark.parametrize("execution_route", ["local", "remote"])
async def test_mcp_tools_serialize_separate_stage_results(
    monkeypatch,
    execution_route,
    blocking,
):
    mock = AsyncMock(return_value=Outcome("error" if blocking else "warning"))
    real = AsyncMock(return_value=Outcome())
    mock_bindings(monkeypatch, mock, real)
    remote = AsyncMock(return_value=Path("artifact.json"))
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", remote)
    arguments = {"kcl_code": "x = 1"}
    if execution_route != "local":
        arguments["session_id"] = "session-id"
    response = await mcp.call_tool(
        "execute_kcl",
        arguments=arguments,
    )
    assert isinstance(response, CallToolResult)
    assert response.structured_content is not None
    result = response.structured_content["result"]
    assert result["ok"] is not blocking
    assert result["mock_preflight"]["status"] == ("failed" if blocking else "succeeded")
    assert result["real_execution"]["status"] == (
        "not_run" if blocking else "succeeded"
    )
    assert result["mock_preflight"]["diagnostics"]["error" if blocking else "warning"]
    if execution_route != "local" and not blocking:
        assert result["path_artifact_graph"] == "artifact.json"


@pytest.mark.asyncio
async def test_invalid_input_returns_failed_preflight(monkeypatch, execution_route):
    mock = AsyncMock(side_effect=AssertionError("must not execute"))
    real = AsyncMock(side_effect=AssertionError("must not execute"))
    mock_bindings(monkeypatch, mock, real)
    result = await execute(execution_route, {})
    assert result.mock_preflight.status == "failed"
    assert result.real_execution.status == "not_run"
    mock.assert_not_called()
    real.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code",
    [
        'import x from "library.kcl"\ny = x\n',
        'import x from "std.kcl"\ny = x\n',
        'import "../assets/model.stl" as model\n',
        'import "C:\\assets\\model.gltf" as model\n',
    ],
)
async def test_inline_filesystem_imports_require_an_explicit_project(
    monkeypatch, execution_route, code
):
    mock = AsyncMock(side_effect=AssertionError("must not read live imports"))
    real = AsyncMock(side_effect=AssertionError("must not execute or upload"))
    mock_bindings(monkeypatch, mock, real)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", real)

    result = await execute(execution_route, {"kcl_code": code})

    assert not result.ok
    assert "Filesystem imports require kcl_path" in result.message
    assert result.real_execution.status == "not_run"
    mock.assert_not_called()
    real.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code",
    [
        '// import "library.kcl"\nx = 1\n',
        '/* import "library.kcl" */\nx = 1\n',
        "x = \"import 'library.kcl'\"\n",
    ],
)
async def test_inline_comments_and_strings_are_allowed(
    monkeypatch, execution_route, code
):
    mock = AsyncMock(return_value=Outcome())
    real = AsyncMock(
        return_value=Outcome() if execution_route == "local" else Path("graph.json")
    )
    mock_bindings(monkeypatch, mock, real)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", real)

    result = await execute(execution_route, {"kcl_code": code})

    assert result.ok
    mock.assert_awaited_once()
    real.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("module", ["std", "std::math"])
async def test_inline_standard_library_imports_pass_native_preflight(
    monkeypatch, execution_route, module
):
    code = (
        "@settings(experimentalFeatures = allow)\n"
        f'import sqrt from "{module}"\nx = sqrt(4)\n'
    )
    real = AsyncMock(
        return_value=Outcome() if execution_route == "local" else Path("graph.json")
    )
    mock_session_binding(monkeypatch, "new_kcl_session_code", real)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", real)

    result = await execute(execution_route, {"kcl_code": code})

    assert result.ok, result.message
    assert result.mock_preflight.status == "succeeded"
    assert result.mock_preflight.diagnostics == {}
    real.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["mock", "real"])
@pytest.mark.parametrize("thrown", [False, True])
@pytest.mark.parametrize("imported", [False, True])
async def test_diagnostics_use_original_source_paths_after_capture_cleanup(
    monkeypatch, tmp_path, stage, thrown, imported
):
    project = tmp_path / "source"
    project.mkdir()
    entry = project / "part.kcl"
    # Imported-module errors are raised by the binding rather than returned.
    code = (
        "x = missingThing\n" if thrown or imported else "x = sqrt(4, unexpected = 1)\n"
    )
    if imported:
        (project / "library.kcl").write_text(code)
        entry.write_text('import "library.kcl" as library\n')
    else:
        entry.write_text(code)
    captured = []
    original_mock = kcl.mock_execute

    async def run(path):
        captured.append(Path(path))
        return await original_mock(path)

    monkeypatch.setattr(
        kcl,
        "mock_execute",
        run if stage == "mock" else AsyncMock(return_value=Outcome()),
    )
    mock_session_binding(
        monkeypatch,
        "new_kcl_session",
        run
        if stage == "real"
        else AsyncMock(side_effect=AssertionError("must not execute")),
    )

    result = await zoo_tools.zoo_execute_kcl(kcl_path=entry)

    current = result.mock_preflight if stage == "mock" else result.real_execution
    report = "\n".join(current.diagnostics["error"])
    assert "zoo-mcp-preflight-" not in result.message + report
    assert str(project / ("library.kcl" if imported else "part.kcl")) in report
    assert report in result.message
    assert report not in current.message
    assert captured and not captured[0].exists()


@pytest.mark.asyncio
async def test_session_timeout_preserves_its_error_family(monkeypatch):
    mock = AsyncMock(return_value=Outcome())
    error = ZooMCPTimeoutError("modeling session deadline expired")
    real = AsyncMock(side_effect=error)
    mock_bindings(monkeypatch, mock, real)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", real)

    result = await execute("project", {"kcl_code": "x = 1"})

    assert not result.ok
    assert result.real_execution.error_family == "ZooMCPTimeoutError"
    assert result.real_execution.diagnostics == {"error": [str(error)]}
    assert str(error) in result.message
    assert str(error) not in result.real_execution.message


@pytest.mark.asyncio
async def test_actual_mock_resolves_imports_from_captured_project(
    monkeypatch,
    tmp_path,
    execution_route,
):
    library = tmp_path / "library.kcl"
    library.write_text("export x = 1\n")
    (tmp_path / "main.kcl").write_text('import x from "library.kcl"\ny = x + 1\n')
    real = AsyncMock(
        return_value=Outcome() if execution_route == "local" else Path("graph.json")
    )
    mock_session_binding(monkeypatch, "new_kcl_session", real)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", real)
    result = await execute(execution_route, {"kcl_path": str(tmp_path)})
    assert result.ok, result
    assert result.mock_preflight.status == "succeeded"
    real.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("has_code_error", [False, True])
async def test_plane_of_mock_limitation_allows_real_execution(
    monkeypatch, execution_route, cube_kcl, has_code_error
):
    code = Path(cube_kcl).read_text() + "\np = planeOf(cube, face = END)\n"
    if has_code_error:
        code += "x = sqrt(4, unexpected = 1)\n"
    real = AsyncMock(
        return_value=Outcome() if execution_route == "local" else Path("graph.json")
    )
    mock_session_binding(monkeypatch, "new_kcl_session_code", real)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", real)

    result = await execute(execution_route, {"kcl_code": code})

    assert result.ok is not has_code_error
    assert (
        "The engine isn't available" in result.mock_preflight.diagnostics["warning"][0]
    )
    assert real.await_count == (0 if has_code_error else 1)
    if has_code_error:
        assert result.mock_preflight.status == "failed"
        assert "`unexpected`" in result.mock_preflight.diagnostics["error"][0]
        assert result.real_execution.status == "not_run"
    else:
        assert result.mock_preflight.status == "succeeded"
        assert result.real_execution.status == "succeeded"


@pytest.mark.asyncio
async def test_mock_limitation_text_in_source_cannot_hide_an_error(
    monkeypatch, execution_route
):
    code = (
        "x = sqrt(4, unexpected = \"The engine isn't available, "
        'so returning an arbitrary incorrect plane")'
    )
    real = AsyncMock(side_effect=AssertionError("must not execute"))
    mock_session_binding(monkeypatch, "new_kcl_session_code", real)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", real)
    result = await execute(execution_route, {"kcl_code": code})
    assert not result.ok
    assert result.mock_preflight.diagnostics["error"]
    assert result.real_execution.status == "not_run"
    real.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("input_is_directory", [False, True])
async def test_capture_ignores_unrelated_files(
    monkeypatch, tmp_path, execution_route, input_is_directory
):
    entry = tmp_path / "main.kcl"
    entry.write_text("x = 1\n")
    # Even a supported CAD extension must not cause an unrelated file read.
    unrelated = tmp_path / "unrelated.step"
    unrelated.write_bytes(b"not a dependency")
    read_bytes = Path.read_bytes

    def guarded_read(path):
        if path == unrelated:
            raise PermissionError("unrelated file is unreadable")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read)
    real = AsyncMock(
        return_value=Outcome() if execution_route == "local" else Path("graph.json")
    )
    mock_session_binding(monkeypatch, "new_kcl_session", real)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", real)
    result = await execute(
        execution_route,
        {"kcl_path": str(tmp_path if input_is_directory else entry)},
    )
    assert result.ok, result
    real.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("reference_kind", ["parent", "absolute", "symlink"])
async def test_external_gltf_buffer_blocks_preflight_and_upload(
    monkeypatch, tmp_path, execution_route, reference_kind
):
    project = tmp_path / "project"
    project.mkdir()
    sentinel = tmp_path / "outside.bin"
    sentinel.write_bytes(b"outside-project sentinel")
    if reference_kind == "absolute":
        reference = sentinel.as_posix()
    elif reference_kind == "symlink":
        try:
            (project / "linked.bin").symlink_to(sentinel)
        except OSError:
            pytest.skip("symlinks are unavailable")
        reference = "linked.bin"
    else:
        reference = "../outside.bin"
    (project / "main.kcl").write_text('import "model.gltf" as model\n')
    (project / "model.gltf").write_text(
        json.dumps(
            {
                "asset": {"version": "2.0"},
                "buffers": [{"uri": reference, "byteLength": 24}],
            }
        )
    )
    mock = AsyncMock(side_effect=AssertionError("must not run preflight"))
    real = AsyncMock(side_effect=AssertionError("must not run or upload"))
    mock_bindings(monkeypatch, mock, real)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", real)

    result = await execute(execution_route, {"kcl_path": str(project)})

    assert not result.ok
    assert "outside the project directory" in result.message
    assert result.real_execution.status == "not_run"
    mock.assert_not_called()
    real.assert_not_called()


@pytest.mark.asyncio
async def test_capture_materializes_linked_modules(
    monkeypatch, tmp_path, execution_route
):
    project = tmp_path / "project"
    project.mkdir()
    shared = project / "library"
    shared.mkdir()
    library = shared / "library.kcl"
    library.write_text("export x = 1\n")
    (shared / "main.kcl").write_text('export import x from "library.kcl"\n')
    try:
        (project / "shared").symlink_to(shared, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks are unavailable")
    (project / "main.kcl").write_text('import x from "shared/main.kcl"\ny = x + 1\n')
    original_mock = kcl.mock_execute
    captured = []

    async def preflight(path):
        captured.append(Path(path).parent)
        outcome = await original_mock(path)
        library.write_text("changed after preflight")
        return outcome

    async def run(*args):
        assert (captured[0] / "shared/library.kcl").read_text() == "export x = 1\n"
        assert not (captured[0] / "shared").is_symlink()
        if execution_route != "local":
            files = {file["path"]: bytes(file["contents"]) for file in args[2]}
            assert files["shared/library.kcl"] == b"export x = 1\n"
            return Path("graph.json")
        return Outcome()

    monkeypatch.setattr(kcl, "mock_execute", preflight)
    mock_session_binding(monkeypatch, "new_kcl_session", run)
    monkeypatch.setattr(zoo_tools, "_execute_resolved_kcl_project", run)
    result = await execute(execution_route, {"kcl_path": str(project)})
    assert result.ok, result
    assert not captured[0].exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_failure", [False, True])
async def test_cancel_during_project_capture_waits_for_worker_cleanup(
    monkeypatch,
    tmp_path,
    worker_failure,
):
    (tmp_path / "main.kcl").write_text("x = 1")
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    destinations = []
    capture = zoo_tools._capture_execution_project

    def worker(path, destination):
        destinations.append(destination)
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=2)
        if worker_failure:
            raise OSError("snapshot read failed")
        return capture(path, destination)

    monkeypatch.setattr(zoo_tools, "_capture_execution_project", worker)
    mock = AsyncMock(side_effect=AssertionError("must not mock execute"))
    real = AsyncMock(side_effect=AssertionError("must not execute"))
    mock_bindings(monkeypatch, mock, real)
    task = asyncio.create_task(zoo_tools.zoo_execute_kcl(kcl_path=tmp_path))
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
        if not destinations:
            task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not destinations[0].exists()
    mock.assert_not_called()
    real.assert_not_called()
