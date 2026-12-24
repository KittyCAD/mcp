from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import random
import stat
import zipfile
import zlib
from collections import OrderedDict
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Generator
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum
from hashlib import sha256
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic
from typing import (
    TYPE_CHECKING,
    Literal,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,
)
from urllib.parse import urlencode, urlsplit, urlunsplit
from uuid import UUID, uuid4
from weakref import WeakKeyDictionary

import aiofiles
import bson
import httpx
import kcl
import msgpack
import trimesh
from kittycad import AsyncKittyCAD
from pydantic import ValidationError
from typing_extensions import TypedDict

if TYPE_CHECKING:

    class FixedLintsProtocol(Protocol):
        """Protocol for kcl.FixedLints - the stub file is missing these attributes."""

        @property
        def new_code(self) -> str: ...
        @property
        def unfixed_lints(self) -> list[kcl.Discovered]: ...


from kittycad.exceptions import KittyCADAPIError, KittyCADClientError
from kittycad.models import (
    ApiCallStatus,
    Axis,
    AxisDirectionPair,
    CreateProjectRequest,
    Direction,
    FaceGetCenter,
    FaceGetGradient,
    FaceGetPosition,
    FileCenterOfMass,
    FileConversion,
    FileExportFormat,
    FileImportFormat,
    FileMass,
    FileSurfaceArea,
    FileVolume,
    IgesImportTargetRepresentation,
    ImageFormat,
    ImportFile,
    InputFormat3d,
    ModelingCmd,
    Point2d,
    Point3d,
    PostEffectType,
    ProjectArchiveFormat,
    StepImportTargetRepresentation,
    System,
    UnitArea,
    UnitDensity,
    UnitLength,
    UnitMass,
    UnitVolume,
    UpdateProjectRequest,
    WebSocketRequest,
    WebSocketResponse,
)
from kittycad.models.input_format3d import (
    OptionFbx,
    OptionGltf,
    OptionIges,
    OptionObj,
    OptionPly,
    OptionSldprt,
    OptionStep,
    OptionStl,
)
from kittycad.models.modeling_cmd import (
    OptionDefaultCameraCenterToSelection,
    OptionDefaultCameraLookAt,
    OptionDefaultCameraSetOrthographic,
    OptionEdgeLinesVisible,
    OptionFaceGetCenter,
    OptionFaceGetGradient,
    OptionFaceGetPosition,
    OptionHighlightSetEntities,
    OptionImportFiles,
    OptionSelectReplace,
    OptionSetOrderIndependentTransparency,
    OptionSetSelectionFilter,
    OptionTakeSnapshot,
    OptionToggleGraphics,
    OptionViewIsometric,
    OptionZoomToFit,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionDefaultCameraLookAt as ResponseDefaultCameraLookAt,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionDefaultCameraSetOrthographic as ResponseDefaultCameraSetOrthographic,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionEdgeLinesVisible as ResponseEdgeLinesVisible,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionFaceGetCenter as ResponseFaceGetCenter,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionFaceGetGradient as ResponseFaceGetGradient,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionFaceGetPosition as ResponseFaceGetPosition,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionImportFiles as ResponseImportFiles,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionSetOrderIndependentTransparency as ResponseSetOrderIndependentTransparency,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionTakeSnapshot as ResponseTakeSnapshot,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionToggleGraphics as ResponseToggleGraphics,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionViewIsometric as ResponseViewIsometric,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionZoomToFit as ResponseZoomToFit,
)
from kittycad.models.ok_web_socket_response_data import OptionModeling
from kittycad.models.success_web_socket_response import SuccessWebSocketResponse
from kittycad.models.web_socket_request import OptionModelingCmdReq
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException

from zoo_mcp import (
    ZooMCPException,
    ZooMCPTimeoutError,
    ctx,
    logger,
)
from zoo_mcp.api_call_events import (
    ApiCallEvent as ApiCallEvent,  # noqa: PLC0414 -- public re-export
)
from zoo_mcp.api_call_events import (
    api_operation,
    record_api_call_event,
)
from zoo_mcp.api_call_events import (
    capture_api_call_events as capture_api_call_events,  # noqa: PLC0414 -- public re-export
)
from zoo_mcp.client_config import get_client_config
from zoo_mcp.interference import MAX_BYTES, analyze_interference
from zoo_mcp.sketch_execution import current_sketch_execution
from zoo_mcp.utils.image_utils import create_image_collage, resize_image
from zoo_mcp.utils.kcl_project import (
    CapturedKclProject,
    check_inline_imports,
    load_kcl_project,
)


def _api_call_id_from_headers(headers: object, *, upgrade: bool = False) -> str | None:
    """Read response correlation headers, preferring x-request-id for upgrades."""
    if not isinstance(headers, (httpx.Headers, dict)):
        # websockets uses its own case-insensitive Headers implementation.
        from websockets.datastructures import Headers

        if not isinstance(headers, Headers):
            return None
    names = (
        ("x-request-id", "x-api-call-id")
        if upgrade
        else ("x-api-call-id", "x-request-id")
    )
    for name in names:
        value = headers.get(name)
        if isinstance(value, str) and value:
            return value
    return None


async def _capture_rest_response(response: httpx.Response) -> None:
    record_api_call_event("rest", _api_call_id_from_headers(response.headers))


def _new_zoo_client() -> AsyncKittyCAD:
    config = get_client_config()
    client = AsyncKittyCAD(
        token=config.token,
        base_url=config.base_url,
        headers=dict(config.headers or {}),
        verify_ssl=ctx,
    )
    # SDK endpoint paths include their leading slash.
    client.base_url = client.base_url.rstrip("/")
    hooks = client.get_http_client().event_hooks
    if _capture_rest_response not in hooks["response"]:
        hooks["response"].append(_capture_rest_response)
    return client


_EXT_ALIASES = {"igs": "iges", "stp": "step"}
SUPPORTED_EXTS = {fmt.value for fmt in FileImportFormat} | _EXT_ALIASES.keys()

# The wall-clock budget for one modeling tool call, measured across every
# websocket send and read. It has to stay under the reconnect budget of
# the conversations driving these tools, so a stalled engine surfaces as a
# retryable error instead of an abandoned request.
MODELING_COMMAND_TIMEOUT = 300.0
MODELING_VIDEO_RESOLUTION = 1024

# Large file-analysis requests are asynchronous. Leave enough headroom under
# the enclosing 300-second tool budget to surface a typed timeout instead of
# letting the caller abandon the request while it is still polling.
FILE_API_CALL_TIMEOUT = 285.0
FILE_API_CALL_POLL_INTERVAL = 1.0

_PENDING_API_CALL_STATUSES = {
    ApiCallStatus.QUEUED,
    ApiCallStatus.UPLOADED,
    ApiCallStatus.IN_PROGRESS,
}

FileApiCall: TypeAlias = (
    FileCenterOfMass | FileConversion | FileMass | FileSurfaceArea | FileVolume
)
_FileApiCallT = TypeVar("_FileApiCallT", bound=FileApiCall)

_ASYNC_FILE_API_CALL_TYPES: dict[type[FileApiCall], str] = {
    FileCenterOfMass: "file_center_of_mass",
    FileConversion: "file_conversion",
    FileMass: "file_mass",
    FileSurfaceArea: "file_surface_area",
    FileVolume: "file_volume",
}


async def _resolve_file_api_call(
    client: AsyncKittyCAD,
    result: object,
    expected_type: type[_FileApiCallT],
    operation_name: str,
    *,
    deadline: float | None = None,
) -> _FileApiCallT:
    """Resolve a synchronous or asynchronous Zoo file API response."""
    if not isinstance(result, expected_type):
        raise ZooMCPException(
            f"Failed to {operation_name}, incorrect return type {type(result)}"
        )

    result_id = getattr(result, "id", None)
    operation_id = str(result_id) if result_id is not None else None
    record_api_call_event("file_operation", operation_id)
    current = result
    if deadline is None:
        deadline = monotonic() + FILE_API_CALL_TIMEOUT

    status = getattr(current, "status", ApiCallStatus.COMPLETED)
    while status in _PENDING_API_CALL_STATUSES:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise ZooMCPTimeoutError(
                f"Timed out waiting for {operation_name} operation {current.id}"
            )

        logger.info(
            "Waiting for %s operation %s (status=%s)",
            operation_name,
            current.id,
            status.value,
        )
        try:
            async with asyncio.timeout(remaining):
                polled = await client.api_calls.get_async_operation(id=current.id)
        except TimeoutError as error:
            raise ZooMCPTimeoutError(
                f"Timed out waiting for {operation_name} operation {current.id}"
            ) from error

        async_result = polled.root
        expected_async_type = _ASYNC_FILE_API_CALL_TYPES[expected_type]
        if getattr(async_result, "type", None) != expected_async_type:
            raise ZooMCPException(
                f"Failed to {operation_name}, async operation {current.id} "
                f"returned {getattr(async_result, 'type', type(async_result))}"
            )

        current = expected_type.model_construct(
            **async_result.model_dump(exclude={"type"})
        )
        status = current.status
        if status in _PENDING_API_CALL_STATUSES:
            remaining = deadline - monotonic()
            if remaining <= 0:
                continue
            await asyncio.sleep(min(FILE_API_CALL_POLL_INTERVAL, remaining))

    if status == ApiCallStatus.FAILED:
        detail = current.error or "the worker returned no error detail"
        raise ZooMCPException(
            f"Failed to {operation_name}, operation {current.id} failed: {detail}"
        )
    if status != ApiCallStatus.COMPLETED:
        raise ZooMCPException(
            f"Failed to {operation_name}, operation {current.id} returned "
            f"unexpected status {status.value}"
        )

    return current


# Mappings from user-facing short strings to kcl PyO3 enum members.
# The kcl unit enums cannot be constructed from strings directly.
UNIT_AREA_MAP: dict[str, kcl.UnitArea] = {
    "cm2": kcl.UnitArea.SquareCentimeters,
    "dm2": kcl.UnitArea.SquareDecimeters,
    "ft2": kcl.UnitArea.SquareFeet,
    "in2": kcl.UnitArea.SquareInches,
    "km2": kcl.UnitArea.SquareKilometers,
    "m2": kcl.UnitArea.SquareMeters,
    "mm2": kcl.UnitArea.SquareMillimeters,
    "yd2": kcl.UnitArea.SquareYards,
}

UNIT_VOLUME_MAP: dict[str, kcl.UnitVolume] = {
    "cm3": kcl.UnitVolume.CubicCentimeters,
    "mm3": kcl.UnitVolume.CubicMillimeters,
    "ft3": kcl.UnitVolume.CubicFeet,
    "in3": kcl.UnitVolume.CubicInches,
    "m3": kcl.UnitVolume.CubicMeters,
    "yd3": kcl.UnitVolume.CubicYards,
    "usfloz": kcl.UnitVolume.FluidOunces,
    "usgal": kcl.UnitVolume.Gallons,
    "l": kcl.UnitVolume.Liters,
    "ml": kcl.UnitVolume.Milliliters,
}

UNIT_LENGTH_MAP: dict[str, kcl.UnitLength] = {
    "cm": kcl.UnitLength.Centimeters,
    "ft": kcl.UnitLength.Feet,
    "in": kcl.UnitLength.Inches,
    "m": kcl.UnitLength.Meters,
    "mm": kcl.UnitLength.Millimeters,
    "yd": kcl.UnitLength.Yards,
}

UNIT_MASS_MAP: dict[str, kcl.UnitMass] = {
    "g": kcl.UnitMass.Grams,
    "kg": kcl.UnitMass.Kilograms,
    "lb": kcl.UnitMass.Pounds,
}

UNIT_DENSITY_MAP: dict[str, kcl.UnitDensity] = {
    "lb:ft3": kcl.UnitDensity.PoundsPerCubicFeet,
    "kg:m3": kcl.UnitDensity.KilogramsPerCubicMeter,
}


_T = TypeVar("_T")


def _parse_unit(value: str, mapping: dict[str, _T], unit_type_name: str) -> _T:
    """Look up a unit enum member from a user-provided string."""
    result = mapping.get(value)
    if result is None:
        valid = ", ".join(f"'{k}'" for k in mapping)
        raise ZooMCPException(
            f"Invalid {unit_type_name} '{value}'. Valid options: {valid}"
        )
    return result


def _normalize_ext(ext: str) -> str:
    """Map a file extension without its leading dot to the SDK format name."""
    ext_lower = ext.lower()
    return _EXT_ALIASES.get(ext_lower, ext_lower)


def _check_kcl_code_or_path(
    kcl_code: str | None,
    kcl_path: Path | str | None,
    require_main_file: bool = True,
) -> None:
    """This is a helper function to check the provided kcl_code or kcl_path for various functions.
        If both are provided, kcl_code is used.
        If kcl_path is a file, it checks if the path is a .kcl file, otherwise raises an exception.
        If kcl_path is a directory, it checks if it contains a main.kcl file in the root, otherwise raises an exception.
        If neither are provided, it raises an exception.

    Args:
        kcl_code (str | None): KCL code
        kcl_path (Path | str | None): KCL path, the path should point to a .kcl file or a directory containing a main.kcl file.
        require_main_file (bool): Whether to require a main.kcl file in the directory if kcl_path is a directory. Default is True.

    Returns:
        None
    """

    # default to using the code if both are provided
    if kcl_code and kcl_path:
        logger.warning("Both code and kcl_path provided, using code")
        kcl_path = None

    if kcl_path:
        kcl_path = Path(kcl_path)
        if not kcl_path.exists():
            logger.error("The provided kcl_path does not exist")
            raise ZooMCPException("The provided kcl_path does not exist")
        if kcl_path.is_file() and kcl_path.suffix != ".kcl":
            logger.error("The provided kcl_path is not a .kcl file")
            raise ZooMCPException("The provided kcl_path is not a .kcl file")
        if (
            kcl_path.is_dir()
            and require_main_file
            and not (kcl_path / "main.kcl").is_file()
        ):
            logger.error(
                "The provided kcl_path directory does not contain a main.kcl file"
            )
            raise ZooMCPException(
                "The provided kcl_path does not contain a main.kcl file"
            )

    if not kcl_code and not kcl_path:
        logger.error("Neither code nor kcl_path provided")
        raise ZooMCPException("Neither code nor kcl_path provided")


# KCL engine connections can hang up transiently. The kcl bindings flag such
# errors via ``KclError.is_retryable()`` so callers can retry them. Mirror the
# retry behavior the bindings' own tests use.
MAX_EXECUTION_ATTEMPTS = 3
EXECUTION_RETRY_BASE_DELAY_SECONDS = 0.25
EXECUTION_RETRY_MAX_DELAY_SECONDS = 2.0
EXECUTION_RETRY_JITTER_SECONDS = 0.25

ExecutionRetryOutcome: TypeAlias = Literal[
    "succeeded",
    "retry_scheduled",
    "recovered",
    "exhausted",
    "terminal_non_retryable",
]


@dataclass(frozen=True, slots=True)
class ExecutionRetryEvent:
    """Privacy-safe outcome from one KCL execution attempt."""

    operation: str
    outcome: ExecutionRetryOutcome
    attempt: int
    max_attempts: int
    delay_seconds: float
    elapsed_seconds: float
    error_family: str | None
    fresh_invocation: bool


_execution_retry_event_buffer: ContextVar[list[ExecutionRetryEvent] | None] = (
    ContextVar("execution_retry_event_buffer", default=None)
)


@contextmanager
def capture_execution_retry_events() -> Generator[
    list[ExecutionRetryEvent], None, None
]:
    """Collect retry events emitted in the current async context."""

    events: list[ExecutionRetryEvent] = []
    token = _execution_retry_event_buffer.set(events)
    try:
        yield events
    finally:
        _execution_retry_event_buffer.reset(token)


async def _emit_execution_retry_event(event: ExecutionRetryEvent) -> None:
    """Record an event without invoking external telemetry during execution."""

    events = _execution_retry_event_buffer.get()
    if events is not None:
        events.append(event)


async def _report_execution_retry_event(
    operation: str,
    outcome: ExecutionRetryOutcome,
    attempt: int,
    started_at: float,
    *,
    delay: float = 0,
    error: Exception | None = None,
    error_family: str | None = None,
) -> None:
    if error_family is None and error is not None:
        error_family = _execution_error_family(error)
    await _emit_execution_retry_event(
        ExecutionRetryEvent(
            operation=operation,
            outcome=outcome,
            attempt=attempt,
            max_attempts=MAX_EXECUTION_ATTEMPTS,
            delay_seconds=delay,
            elapsed_seconds=monotonic() - started_at,
            error_family=error_family,
            fresh_invocation=True,
        )
    )


def _execution_error_family(error: Exception) -> str:
    """Return a stable error family without exposing an exception message."""

    if isinstance(error, kcl.KclError):
        message = error.args[0] if error.args else None
        if isinstance(message, str) and message.startswith("KCL EngineHangup error"):
            return "EngineHangup"
        return "KclError"
    return type(error).__name__


def _execution_retry_delay(attempt: int) -> float:
    """Calculate capped exponential backoff with additive jitter."""

    backoff = min(
        EXECUTION_RETRY_BASE_DELAY_SECONDS * (2 ** (attempt - 1)),
        EXECUTION_RETRY_MAX_DELAY_SECONDS,
    )
    return backoff + random.uniform(0, EXECUTION_RETRY_JITTER_SECONDS)


_KclCoro = Callable[..., Awaitable[_T]]


async def _execute_with_retries(
    async_fn: _KclCoro[_T],
    *args: object,
    _operation: str | None = None,
    _result_error_family: Callable[[_T], str | None] | None = None,
    **kwargs: object,
) -> _T:
    """Run a KCL coroutine with finite, observable retries.

    The kcl bindings raise ``kcl.KclError`` for execution failures and expose
    ``is_retryable()`` so transient errors (e.g. an engine hangup) can be
    retried instead of bubbling up. Each attempt invokes the binding again;
    whether the binding opens a connection depends on its pre-execution
    validation. Non-retryable errors are re-raised immediately. The retry count
    and backoff delays are bounded.

    Args:
        async_fn: The kcl coroutine function to call (e.g. ``kcl.execute_code``).
        *args: Positional arguments forwarded to ``async_fn``.
        _operation: Stable, privacy-safe operation name for retry events.
        _result_error_family: Optional classifier for APIs that return failures
            as values instead of raising them.
        **kwargs: Keyword arguments forwarded to ``async_fn``.

    Returns:
        Whatever ``async_fn`` returns on success.
    """
    started_at = monotonic()
    operation = _operation or getattr(async_fn, "__name__", type(async_fn).__name__)

    for attempt in range(1, MAX_EXECUTION_ATTEMPTS + 1):
        try:
            result = await async_fn(*args, **kwargs)
        except Exception as error:
            is_retryable = getattr(error, "is_retryable", None)
            retryable = callable(is_retryable) and is_retryable()
            if retryable and attempt < MAX_EXECUTION_ATTEMPTS:
                delay = _execution_retry_delay(attempt)
                await _report_execution_retry_event(
                    operation,
                    "retry_scheduled",
                    attempt,
                    started_at,
                    delay=delay,
                    error=error,
                )
                logger.warning(
                    "Retryable KCL execution error; scheduling attempt %d/%d "
                    "in %.3fs (error_family=%s)",
                    attempt + 1,
                    MAX_EXECUTION_ATTEMPTS,
                    delay,
                    _execution_error_family(error),
                )
                await asyncio.sleep(delay)
                continue

            outcome: ExecutionRetryOutcome = (
                "exhausted" if retryable else "terminal_non_retryable"
            )
            await _report_execution_retry_event(
                operation, outcome, attempt, started_at, error=error
            )
            raise

        result_error_family = (
            _result_error_family(result) if _result_error_family else None
        )
        if result_error_family is not None:
            await _report_execution_retry_event(
                operation,
                "terminal_non_retryable",
                attempt,
                started_at,
                error_family=result_error_family,
            )
        else:
            await _report_execution_retry_event(
                operation,
                "succeeded" if attempt == 1 else "recovered",
                attempt,
                started_at,
            )
        return result

    raise AssertionError("unreachable")


FinalPreview: TypeAlias = Callable[[Callable[[int], Awaitable[bytes]]], Awaitable[None]]
ProgressivePreview: TypeAlias = tuple[
    int, Callable[[], bool], Callable[[bytes | None, str | None], None]
]


class _PreviewOptions(TypedDict, total=False):
    progressive_preview: ProgressivePreview


async def _open_kcl_session(
    kcl_code: str | None,
    kcl_path: Path | str | None,
    *,
    highlight_edges: bool | None = None,
    video_res_width: int | None = None,
    video_res_height: int | None = None,
    progressive_preview: ProgressivePreview | None = None,
) -> kcl.KclSession:
    """Execute once and capture connection IDs before any follow-up work.

    Call inside the retry attempt that owns this execution. The caller owns the
    returned session and must close it. Failures before a session returns have
    no accessible IDs in the KCL bindings.
    """
    session: kcl.KclSession | None = None
    try:
        config = get_client_config()
        # Published KCL bindings do not yet declare the optional preview argument.
        preview_options: _PreviewOptions = {}
        if progressive_preview and hasattr(kcl.KclSession, "preview_export"):
            preview_options["progressive_preview"] = progressive_preview
        if kcl_code is not None:
            session = await kcl.new_kcl_session_code(
                kcl_code,
                geometry_only=True,
                highlight_edges=highlight_edges,
                video_res_width=video_res_width,
                video_res_height=video_res_height,
                token=config.token,
                base_url=config.base_url,
                headers=config.headers,
                **preview_options,  # ty: ignore[unknown-argument]
            )
        else:
            assert kcl_path is not None
            session = await kcl.new_kcl_session(
                str(kcl_path),
                geometry_only=True,
                highlight_edges=highlight_edges,
                video_res_width=video_res_width,
                video_res_height=video_res_height,
                token=config.token,
                base_url=config.base_url,
                headers=config.headers,
                **preview_options,  # ty: ignore[unknown-argument]
            )
        record_api_call_event(
            "kcl",
            session.api_call_id,
            websocket_upgrade_request_id=session.websocket_upgrade_request_id,
        )
        return session
    except BaseException:
        if session is not None:
            await session.close()
        raise


async def _execute_kcl_with_retries(
    use_session: Callable[[kcl.KclSession], Awaitable[_T]],
    kcl_code: str | None,
    kcl_path: Path | str | None,
    *,
    _operation: str,
) -> _T:
    """Retry execution and its requested work, closing each attempt's session."""

    async def invoke() -> _T:
        session = await _open_kcl_session(kcl_code, kcl_path)
        try:
            return await use_session(session)
        finally:
            await session.close()

    return await _execute_with_retries(invoke, _operation=_operation)


# Issue severities surfaced from an execution outcome, in descending order of
# severity. Each entry maps a ``kcl.CompilationIssue`` predicate to the label
# used when rendering that issue's report. ``is_fatal`` is checked before
# ``is_err`` because a fatal issue may also report as an error.
_EXECUTION_ISSUE_SEVERITIES = (
    ("fatal", "is_fatal"),
    ("error", "is_err"),
    ("warning", "is_warning"),
)


# zoo-kcl 0.3.184 reports this mock-engine limitation as an error even for valid
# planeOf calls. Match the raw diagnostic exactly, never its rendered source
# excerpt, and leave all other errors (including fatal issues) blocking.
_MOCK_ENGINE_LIMITATIONS = frozenset(
    {"The engine isn't available, so returning an arbitrary incorrect plane"}
)


def _format_execution_issues(
    outcome: kcl.ExecOutcome, *, mock: bool = False
) -> dict[str, list[str]]:
    """Render compilation issues from an execution outcome, grouped by severity.

    ``kcl.execute`` / ``kcl.execute_code`` return an ``ExecOutcome`` whose
    ``issues()`` may include warning-, error-, and fatal-level
    ``CompilationIssue``s (e.g. a CSG subtract with no overlap surfaces as a
    warning). Each issue is rendered to a miette report string with the
    relevant source snippet and bucketed by its severity.

    Args:
        outcome: The outcome returned by a kcl execution call.
        mock: Report known engine-unavailable diagnostics as warnings. This
            applies only to mock outcomes; real execution keeps its severities.

    Returns:
        A mapping of severity label (``"fatal"``, ``"error"``, ``"warning"``)
        to the rendered reports at that level. Severity levels with no issues
        are omitted.
    """
    issues: dict[str, list[str]] = {}
    for issue in outcome.issues():
        for severity, predicate in _EXECUTION_ISSUE_SEVERITIES:
            if getattr(issue, predicate)():
                if (
                    mock
                    and severity == "error"
                    and issue.message() in _MOCK_ENGINE_LIMITATIONS
                ):
                    severity = "warning"
                issues.setdefault(severity, []).append(outcome.report(issue))
                break
    return issues


def _execution_issues_message(issues: dict[str, list[str]]) -> str:
    """Render grouped KCL execution issues using the public tool message format."""
    sections = [
        f"{label}:\n\n" + "\n\n".join(issues[severity])
        for severity, label in (
            ("fatal", "Fatal issues"),
            ("error", "Errors"),
            ("warning", "Warnings"),
        )
        if severity in issues
    ]
    return "KCL code execution completed with the following issues:\n\n" + "\n\n".join(
        sections
    )


class KCLExportFormat(Enum):
    formats = {  # noqa: RUF012
        "fbx": kcl.FileExportFormat.Fbx,
        "gltf": kcl.FileExportFormat.Gltf,
        "glb": kcl.FileExportFormat.Glb,
        "iges": kcl.FileExportFormat.Iges,
        "obj": kcl.FileExportFormat.Obj,
        "ply": kcl.FileExportFormat.Ply,
        "step": kcl.FileExportFormat.Step,
        "stl": kcl.FileExportFormat.Stl,
    }


class CameraView(Enum):
    views = {  # noqa: RUF012
        "front": {
            "up": [0.0, 0.0, 1.0],
            "vantage": [0.0, -1.0, 0.0],
            "center": [0.0, 0.0, 0.0],
        },
        "back": {
            "up": [0.0, 0.0, 1.0],
            "vantage": [0.0, 1.0, 0.0],
            "center": [0.0, 0.0, 0.0],
        },
        "left": {
            "up": [0.0, 0.0, 1.0],
            "vantage": [-1.0, 0.0, 0.0],
            "center": [0.0, 0.0, 0.0],
        },
        "right": {
            "up": [0.0, 0.0, 1.0],
            "vantage": [1.0, 0.0, 0.0],
            "center": [0.0, 0.0, 0.0],
        },
        "top": {
            "up": [0.0, 1.0, 0.0],
            "vantage": [0.0, 0.0, 1.0],
            "center": [0.0, 0.0, 0.0],
        },
        "bottom": {
            "up": [0.0, -1.0, 0.0],
            "vantage": [0.0, 0.0, -1.0],
            "center": [0.0, 0.0, 0.0],
        },
        "isometric": {
            "up": [0.0, 0.0, 1.0],
            "vantage": [1.0, -1.0, 1.0],
            "center": [0.0, 0.0, 0.0],
        },
        "isometric_front_right": {
            "up": [0.0, 0.0, 1.0],
            "vantage": [1.0, -1.0, 1.0],
            "center": [0.0, 0.0, 0.0],
        },
        "isometric_front_left": {
            "up": [0.0, 0.0, 1.0],
            "vantage": [-1.0, -1.0, 1.0],
            "center": [0.0, 0.0, 0.0],
        },
        "isometric_back_right": {
            "up": [0.0, 0.0, 1.0],
            "vantage": [1.0, 1.0, 1.0],
            "center": [0.0, 0.0, 0.0],
        },
        "isometric_back_left": {
            "up": [0.0, 0.0, 1.0],
            "vantage": [-1.0, 1.0, 1.0],
            "center": [0.0, 0.0, 0.0],
        },
    }

    @staticmethod
    def to_kittycad_camera(view: dict[str, list[float]]) -> OptionDefaultCameraLookAt:
        return OptionDefaultCameraLookAt(
            up=Point3d(
                x=view["up"][0],
                y=view["up"][1],
                z=view["up"][2],
            ),
            vantage=Point3d(
                x=view["vantage"][0],
                y=view["vantage"][1],
                z=view["vantage"][2],
            ),
            center=Point3d(
                x=view["center"][0],
                y=view["center"][1],
                z=view["center"][2],
            ),
        )

    @staticmethod
    def to_kcl_camera(view: dict[str, list[float]]) -> kcl.CameraLookAt:
        return kcl.CameraLookAt(
            vantage=kcl.Point3d(*view["vantage"]),
            center=kcl.Point3d(*view["center"]),
            up=kcl.Point3d(*view["up"]),
        )


@api_operation
async def zoo_calculate_center_of_mass(
    file_path: Path | str,
    unit_length: str,
) -> dict[str, float]:
    """Calculate the center of mass of the file

    Args:
        file_path(Path | str): The path to the file. The file should be one of the supported formats: .fbx, .gltf, .iges, .igs, .obj, .ply, .sldprt, .step, .stp, .stl (case-insensitive)
        unit_length(str): The unit length to return. This should be one of 'cm', 'ft', 'in', 'm', 'mm', 'yd'

    Returns:
        dict[str]: If the center of mass can be calculated return the center of mass as a dictionary with x, y, and z keys
    """
    file_path = Path(file_path)

    logger.info("Calculating center of mass for %s", str(file_path.resolve()))

    async with aiofiles.open(file_path, "rb") as inp:
        data = await inp.read()

    src_format = FileImportFormat(_normalize_ext(file_path.suffix.split(".")[1]))

    async with _new_zoo_client() as client:
        result = await client.file.create_file_center_of_mass(
            src_format=src_format,
            body=data,
            output_unit=UnitLength(unit_length),
        )
        result = await _resolve_file_api_call(
            client,
            result,
            FileCenterOfMass,
            "calculate center of mass",
        )

    com = result.center_of_mass.to_dict() if result.center_of_mass is not None else None

    if com is None:
        raise ZooMCPException(
            "Failed to calculate center of mass, no center of mass returned"
        )

    return com


@api_operation
async def zoo_calculate_mass(
    file_path: Path | str,
    unit_mass: str,
    unit_density: str,
    density: float,
) -> float:
    """Calculate the mass of the file in the requested unit

    Args:
        file_path(Path | str): The path to the file. The file should be one of the supported formats: .fbx, .gltf, .iges, .igs, .obj, .ply, .sldprt, .step, .stp, .stl (case-insensitive)
        unit_mass(str): The unit mass to return. This should be one of 'g', 'kg', 'lb'.
        unit_density(str): The unit density of the material. This should be one of 'lb:ft3', 'kg:m3'.
        density(float): The density of the material.

    Returns:
        float | None: If the mass of the file can be calculated, return the mass in the requested unit
    """

    file_path = Path(file_path)

    logger.info("Calculating mass for %s", str(file_path.resolve()))

    async with aiofiles.open(file_path, "rb") as inp:
        data = await inp.read()

    src_format = FileImportFormat(_normalize_ext(file_path.suffix.split(".")[1]))

    async with _new_zoo_client() as client:
        result = await client.file.create_file_mass(
            output_unit=UnitMass(unit_mass),
            src_format=src_format,
            body=data,
            material_density_unit=UnitDensity(unit_density),
            material_density=density,
        )
        result = await _resolve_file_api_call(
            client,
            result,
            FileMass,
            "calculate mass",
        )

    mass = result.mass

    if mass is None:
        raise ZooMCPException("Failed to calculate mass, no mass returned")

    return mass


@api_operation
async def zoo_calculate_surface_area(file_path: Path | str, unit_area: str) -> float:
    """Calculate the surface area of the file in the requested unit

    Args:
        file_path (Path | str): The path to the file. The file should be one of the supported formats: .fbx, .gltf, .iges, .igs, .obj, .ply, .sldprt, .step, .stp, .stl (case-insensitive)
        unit_area (str): The unit area to return. This should be one of 'cm2', 'dm2', 'ft2', 'in2', 'km2', 'm2', 'mm2', 'yd2'.

    Returns:
        float: If the surface area can be calculated return the surface area
    """

    file_path = Path(file_path)

    logger.info("Calculating surface area for %s", str(file_path.resolve()))

    async with aiofiles.open(file_path, "rb") as inp:
        data = await inp.read()

    src_format = FileImportFormat(_normalize_ext(file_path.suffix.split(".")[1]))

    async with _new_zoo_client() as client:
        result = await client.file.create_file_surface_area(
            output_unit=UnitArea(unit_area),
            src_format=src_format,
            body=data,
        )
        result = await _resolve_file_api_call(
            client,
            result,
            FileSurfaceArea,
            "calculate surface area",
        )

    surface_area = result.surface_area

    if surface_area is None:
        raise ZooMCPException(
            "Failed to calculate surface area, no surface area returned"
        )

    return surface_area


@api_operation
async def zoo_calculate_volume(file_path: Path | str, unit_vol: str) -> float:
    """Calculate the volume of the file in the requested unit

    Args:
        file_path (Path | str): The path to the file. The file should be one of the supported formats: .fbx, .gltf, .iges, .igs, .obj, .ply, .sldprt, .step, .stp, .stl (case-insensitive)
        unit_vol (str): The unit volume to return. This should be one of 'cm3', 'ft3', 'in3', 'm3', 'mm3', 'yd3', 'usfloz', 'usgal', 'l', 'ml'.

    Returns:
        float: If the volume of the file can be calculated, return the volume in the requested unit
    """

    file_path = Path(file_path)

    logger.info("Calculating volume for %s", str(file_path.resolve()))

    async with aiofiles.open(file_path, "rb") as inp:
        data = await inp.read()

    src_format = FileImportFormat(_normalize_ext(file_path.suffix.split(".")[1]))

    async with _new_zoo_client() as client:
        result = await client.file.create_file_volume(
            output_unit=UnitVolume(unit_vol),
            src_format=src_format,
            body=data,
        )
        result = await _resolve_file_api_call(
            client,
            result,
            FileVolume,
            "calculate volume",
        )

    volume = result.volume

    if volume is None:
        raise ZooMCPException("Failed to calculate volume, no volume returned")

    return volume


def _get_input_format(ext: str) -> InputFormat3d | None:
    # The SDK defaults for STEP and IGES are plain dicts, which warn on serialization.
    coords = System(
        forward=AxisDirectionPair(axis=Axis.Y, direction=Direction.NEGATIVE),
        up=AxisDirectionPair(axis=Axis.Z, direction=Direction.POSITIVE),
    )
    match _normalize_ext(ext):
        case "fbx":
            return InputFormat3d(OptionFbx())
        case "gltf":
            return InputFormat3d(OptionGltf())
        case "iges":
            return InputFormat3d(
                OptionIges(
                    coords=coords,
                    split_closed_faces=False,
                    target_representation=IgesImportTargetRepresentation.MESH,
                )
            )
        case "obj":
            return InputFormat3d(OptionObj(coords=coords, units=UnitLength.MM))
        case "ply":
            return InputFormat3d(OptionPly(coords=coords, units=UnitLength.MM))
        case "sldprt":
            return InputFormat3d(OptionSldprt(split_closed_faces=True))
        case "step":
            return InputFormat3d(
                OptionStep(
                    coords=coords,
                    split_closed_faces=False,
                    target_representation=StepImportTargetRepresentation.MESH,
                )
            )
        case "stl":
            return InputFormat3d(OptionStl(coords=coords, units=UnitLength.MM))
    return None


@api_operation
async def zoo_import_cad_file(session_id: str, input_file: Path | str) -> str:
    """Import a CAD file into the scene and return the imported object's id.

    STEP and IGES files are imported as meshes without a B-rep fallback.
    """
    input_file = Path(input_file)

    input_ext = input_file.suffix.split(".")[-1].lower()
    if input_ext not in SUPPORTED_EXTS:
        raise ZooMCPException(
            f"'{input_file.name}' does not have a supported CAD extension; "
            f"expected one of {sorted(SUPPORTED_EXTS)}"
        )

    input_format = _get_input_format(input_ext)
    if input_format is None:
        raise ZooMCPException(f"'{input_ext}' files cannot be imported")

    command_id = uuid4()
    # Extension and byte size only; the file contents are customer data.
    file_size = input_file.stat().st_size
    deadline = _Deadline()

    def log_stage(stage: str, outcome: str) -> None:
        logger.info(
            "CAD import %s: session=%s request_id=%s ext=%s bytes=%d "
            "elapsed=%.3fs outcome=%s",
            stage,
            session_id,
            command_id,
            input_ext,
            file_size,
            deadline.elapsed,
            outcome,
        )

    async with aiofiles.open(input_file, "rb") as data:
        contents = await data.read()

    async with _modeling_websocket(session_id) as ws:
        request = WebSocketRequest(
            OptionModelingCmdReq(
                cmd=ModelingCmd(
                    OptionImportFiles(
                        files=[ImportFile(data=contents, path=input_file.name)],
                        format=input_format,
                    )
                ),
                cmd_id=command_id,
            )
        )
        # BSON carries the file as raw bytes and the command ID as a string.
        payload = request.model_dump(exclude_none=True)
        payload["cmd_id"] = str(command_id)
        try:
            await _send_modeling_frame(
                ws,
                bson.encode(payload),
                deadline,
                "CAD file import",
            )
            log_stage("sent", "awaiting-engine-response")
            response = await _await_modeling_response(
                ws,
                command_id,
                ResponseImportFiles,
                "CAD file import",
                deadline,
            )
        except ZooMCPTimeoutError:
            log_stage("finished", "timeout")
            raise
        except ZooMCPException as error:
            log_stage("finished", f"failed ({error})")
            raise

        log_stage("finished", "imported")
        return str(response.data.object_id)


@api_operation
async def zoo_calculate_cad_physical_properties(
    file_path: Path | str,
    unit_length: str,
    unit_mass: str,
    unit_density: str,
    density: float,
    unit_area: str,
    unit_vol: str,
) -> dict:
    """Calculate physical properties (volume, mass, surface area, center of mass, bounding box) of a CAD file.

    NOTE: The bounding box will be returned in the same unit length as the original CAD file.

    Args:
        file_path (Path | str): The path to the file. The file should be one of the supported formats: .fbx, .gltf, .iges, .igs, .obj, .ply, .sldprt, .step, .stp, .stl (case-insensitive)
        unit_length (str): The unit of length for center of mass. One of 'cm', 'ft', 'in', 'm', 'mm', 'yd'.
        unit_mass (str): The unit of mass for the mass result. One of 'g', 'kg', 'lb'.
        unit_density (str): The unit of density for the material. One of 'lb:ft3', 'kg:m3'.
        density (float): The density of the material.
        unit_area (str): The unit of area for surface area. One of 'cm2', 'dm2', 'ft2', 'in2', 'km2', 'm2', 'mm2', 'yd2'.
        unit_vol (str): The unit of volume. One of 'cm3', 'ft3', 'in3', 'm3', 'mm3', 'yd3', 'usfloz', 'usgal', 'l', 'ml'.

    Returns:
        dict: A dictionary with keys 'volume', 'mass', 'surface_area', 'center_of_mass', and 'bounding_box'.
    """
    file_path = Path(file_path)

    logger.info("Calculating physical properties for %s", str(file_path.resolve()))

    async with aiofiles.open(file_path, "rb") as inp:
        data = await inp.read()

    normalized_ext = _normalize_ext(file_path.suffix.split(".")[1])
    src_format = FileImportFormat(normalized_ext)
    deadline = monotonic() + FILE_API_CALL_TIMEOUT

    async with _new_zoo_client() as client:
        volume_result = await client.file.create_file_volume(
            output_unit=UnitVolume(unit_vol),
            src_format=src_format,
            body=data,
        )
        volume_result = await _resolve_file_api_call(
            client,
            volume_result,
            FileVolume,
            "calculate volume",
            deadline=deadline,
        )
        if volume_result.volume is None:
            raise ZooMCPException("Failed to calculate volume")

        mass_result = await client.file.create_file_mass(
            output_unit=UnitMass(unit_mass),
            src_format=src_format,
            body=data,
            material_density_unit=UnitDensity(unit_density),
            material_density=density,
        )
        mass_result = await _resolve_file_api_call(
            client,
            mass_result,
            FileMass,
            "calculate mass",
            deadline=deadline,
        )
        if mass_result.mass is None:
            raise ZooMCPException("Failed to calculate mass")

        sa_result = await client.file.create_file_surface_area(
            output_unit=UnitArea(unit_area),
            src_format=src_format,
            body=data,
        )
        sa_result = await _resolve_file_api_call(
            client,
            sa_result,
            FileSurfaceArea,
            "calculate surface area",
            deadline=deadline,
        )
        if sa_result.surface_area is None:
            raise ZooMCPException("Failed to calculate surface area")

        com_result = await client.file.create_file_center_of_mass(
            src_format=src_format,
            body=data,
            output_unit=UnitLength(unit_length),
        )
        com_result = await _resolve_file_api_call(
            client,
            com_result,
            FileCenterOfMass,
            "calculate center of mass",
            deadline=deadline,
        )
        if com_result.center_of_mass is None:
            raise ZooMCPException("Failed to calculate center of mass")

        if normalized_ext == "stl":
            stl_data = data
        else:
            stl_result = await client.file.create_file_conversion(
                src_format=src_format,
                output_format=FileExportFormat.STL,
                body=data,
            )
            stl_result = await _resolve_file_api_call(
                client,
                stl_result,
                FileConversion,
                "convert file for bounding box calculation",
                deadline=deadline,
            )
            if stl_result.outputs is None or len(stl_result.outputs) == 0:
                raise ZooMCPException(
                    "Failed to convert file for bounding box calculation, no output"
                )
            stl_data = next(iter(stl_result.outputs.values()))

    bbox = await asyncio.to_thread(_compute_stl_bounding_box, stl_data)

    physical_properties = {
        "volume": volume_result.volume,
        "mass": mass_result.mass,
        "surface_area": sa_result.surface_area,
        "center_of_mass": com_result.center_of_mass.to_dict(),
        "bounding_box": bbox,
    }

    return physical_properties


@api_operation
async def zoo_calculate_kcl_physical_properties(
    kcl_code: str | None,
    kcl_path: Path | str | None,
    unit_length: str,
    unit_mass: str,
    unit_density: str,
    density: float,
    unit_area: str,
    unit_vol: str,
) -> dict:
    """Calculate physical properties (volume, mass, surface area, center of mass, bounding box) of a KCL model.

    Either kcl_code or kcl_path must be provided. If kcl_path is provided, it should point
    to a .kcl file or a directory containing a main.kcl file.

    Args:
        kcl_code (str | None): KCL code to evaluate.
        kcl_path (Path | str | None): Path to a .kcl file or a directory containing a main.kcl file.
        unit_length (str): The unit of length for center of mass and bounding box. One of 'cm', 'ft', 'in', 'm', 'mm', 'yd'.
        unit_mass (str): The unit of mass for the mass result. One of 'g', 'kg', 'lb'.
        unit_density (str): The unit of density for the material. One of 'lb:ft3', 'kg:m3'.
        density (float): The density of the material.
        unit_area (str): The unit of area for surface area. One of 'cm2', 'dm2', 'ft2', 'in2', 'km2', 'm2', 'mm2', 'yd2'.
        unit_vol (str): The unit of volume. One of 'cm3', 'ft3', 'in3', 'm3', 'mm3', 'yd3', 'usfloz', 'usgal', 'l', 'ml'.

    Returns:
        dict: A dictionary with keys 'volume', 'mass', 'surface_area', 'center_of_mass', and 'bounding_box'.
    """
    logger.info("Calculating physical properties of KCL")

    _check_kcl_code_or_path(kcl_code, kcl_path)

    request = kcl.PhysicalPropertiesRequest()
    request.set_surface_area(_parse_unit(unit_area, UNIT_AREA_MAP, "unit_area"))
    request.set_volume(_parse_unit(unit_vol, UNIT_VOLUME_MAP, "unit_volume"))
    request.set_center_of_mass(_parse_unit(unit_length, UNIT_LENGTH_MAP, "unit_length"))
    request.set_bounding_box(_parse_unit(unit_length, UNIT_LENGTH_MAP, "unit_length"))
    request.set_mass(
        output_unit=_parse_unit(unit_mass, UNIT_MASS_MAP, "unit_mass"),
        material_density=density,
        material_density_unit=_parse_unit(
            unit_density, UNIT_DENSITY_MAP, "unit_density"
        ),
    )

    async def measure(session: kcl.KclSession) -> kcl.PhysicalPropertiesResponse:
        return await session.measure(request)

    response = await _execute_kcl_with_retries(
        measure, kcl_code, kcl_path, _operation="calculate_kcl_physical_properties"
    )

    volume = response.get_volume()
    com = response.get_center_of_mass()
    sa = response.get_surface_area()
    mass = response.get_mass()
    bbox = response.get_bounding_box()
    bbox_center = bbox.get_center()
    bbox_dims = bbox.get_dimensions()

    physical_properties = {
        "volume": volume,
        "mass": mass,
        "surface_area": sa,
        "center_of_mass": {"x": com.x, "y": com.y, "z": com.z},
        "bounding_box": {
            "center": {"x": bbox_center.x, "y": bbox_center.y, "z": bbox_center.z},
            "dimensions": {"x": bbox_dims.x, "y": bbox_dims.y, "z": bbox_dims.z},
        },
    }

    return physical_properties


def _compute_stl_bounding_box(stl_data: bytes) -> dict:
    """Load an STL file with trimesh and compute the bounding box.

    Args:
        stl_data: Raw bytes of an STL file (binary or ASCII).

    Returns:
        dict with 'center' (dict with x,y,z) and 'dimensions' (dict with x,y,z).
    """
    if len(stl_data) == 0:
        raise ZooMCPException("STL data is empty")

    mesh = trimesh.load(io.BytesIO(stl_data), file_type="stl")

    if not hasattr(mesh, "bounds") or mesh.bounds is None:
        raise ZooMCPException("Failed to compute bounding box from STL data")

    bounds = mesh.bounds  # [[min_x, min_y, min_z], [max_x, max_y, max_z]]
    center = (bounds[0] + bounds[1]) / 2
    dimensions = bounds[1] - bounds[0]

    return {
        "center": {"x": float(center[0]), "y": float(center[1]), "z": float(center[2])},
        "dimensions": {
            "x": float(dimensions[0]),
            "y": float(dimensions[1]),
            "z": float(dimensions[2]),
        },
    }


@api_operation
async def zoo_calculate_bounding_box_kcl(
    unit_length: str,
    kcl_code: str | None = None,
    kcl_path: Path | str | None = None,
) -> dict:
    """Calculate the bounding box of a KCL model.

    Either kcl_code or kcl_path must be provided. If kcl_path is provided, it should point
    to a .kcl file or a directory containing a main.kcl file.

    Args:
        kcl_code (str | None): KCL code to evaluate.
        kcl_path (Path | str | None): Path to a .kcl file or a directory containing a main.kcl file.
        unit_length(str): The unit length to return. This should be one of 'cm', 'ft', 'in', 'm', 'mm', 'yd'

    Returns:
        dict: A dictionary with 'center' (dict with x,y,z) and 'dimensions' (dict with x,y,z).
    """
    logger.info("Calculating bounding box of KCL")

    _check_kcl_code_or_path(kcl_code, kcl_path)

    request = kcl.PhysicalPropertiesRequest()
    request.set_bounding_box(_parse_unit(unit_length, UNIT_LENGTH_MAP, "unit_length"))

    async def measure(session: kcl.KclSession) -> kcl.PhysicalPropertiesResponse:
        return await session.measure(request)

    measurements = await _execute_kcl_with_retries(
        measure, kcl_code, kcl_path, _operation="calculate_bounding_box_kcl"
    )
    response = measurements.get_bounding_box()

    center = response.get_center()
    dims = response.get_dimensions()

    return {
        "center": {"x": center.x, "y": center.y, "z": center.z},
        "dimensions": {"x": dims.x, "y": dims.y, "z": dims.z},
    }


@api_operation
async def zoo_calculate_bounding_box_cad(
    file_path: Path | str,
) -> dict:
    """Calculate the bounding box of a CAD file.

    Converts the CAD file to STL via the Zoo API, then parses the mesh to compute the bounding box.

    Args:
        file_path (Path | str): The path to the CAD file. Supported formats: .fbx, .gltf, .iges, .igs, .obj, .ply, .sldprt, .step, .stp, .stl (case-insensitive)

    Returns:
        dict: A dictionary with 'center' (dict with x,y,z) and 'dimensions' (dict with x,y,z). The unit of the center and dimensions is the same as original unit of the CAD file.
    """
    file_path = Path(file_path)

    logger.info("Calculating bounding box for %s", str(file_path.resolve()))

    async with aiofiles.open(file_path, "rb") as inp:
        data = await inp.read()

    normalized_ext = _normalize_ext(file_path.suffix.split(".")[1])

    # If the file is already STL, parse it directly
    if normalized_ext == "stl":
        return await asyncio.to_thread(_compute_stl_bounding_box, data)

    src_format = FileImportFormat(normalized_ext)

    # Convert to STL to get mesh data for bounding box computation
    async with _new_zoo_client() as client:
        stl_result = await client.file.create_file_conversion(
            src_format=src_format,
            output_format=FileExportFormat.STL,
            body=data,
        )
        stl_result = await _resolve_file_api_call(
            client,
            stl_result,
            FileConversion,
            "convert file for bounding box calculation",
        )

    if stl_result.outputs is None or len(stl_result.outputs) == 0:
        raise ZooMCPException(
            "Failed to convert file for bounding box calculation, no output"
        )

    stl_data = next(iter(stl_result.outputs.values()))

    return await asyncio.to_thread(_compute_stl_bounding_box, stl_data)


@dataclass(frozen=True)
class _ExportDestination:
    format: FileExportFormat
    file: Path | None = None
    directory: Path | None = None

    async def write(self, contents: bytes) -> Path:
        """Open the destination only after the exporter has returned its contents."""
        if self.file is not None:
            async with aiofiles.open(self.file, "wb") as out:
                await out.write(contents)
            return self.file

        async with aiofiles.tempfile.NamedTemporaryFile(
            dir=self.directory, suffix=f".{self.format.value}", delete=False
        ) as out:
            await out.write(contents)
            return Path(out.name)


def _resolve_export_destination(
    export_path: Path | str | None, export_format: str | None
) -> _ExportDestination:
    """Infer the format from a filename or default to STEP for a temporary file."""

    def parse_format(name: str) -> FileExportFormat:
        try:
            return FileExportFormat(_normalize_ext(name))
        except ValueError as exc:
            raise ZooMCPException(f"Unsupported export format '{name}'") from exc

    requested = parse_format(export_format) if export_format is not None else None
    path = Path(export_path) if export_path is not None else None
    if path is None or path.is_dir():
        return _ExportDestination(requested or FileExportFormat.STEP, directory=path)
    if not path.suffix:
        raise ZooMCPException(
            "Provide an output filename with an extension or an existing directory"
        )

    inferred = parse_format(path.suffix[1:])
    if requested is not None and requested != inferred:
        raise ZooMCPException(
            f"Export format '{requested}' does not match destination extension '{path.suffix}'"
        )
    return _ExportDestination(inferred, file=path)


@api_operation
async def zoo_convert_cad_file(
    input_file: Path | str,
    export_path: Path | str | None = None,
    export_format: FileExportFormat | str | None = None,
) -> Path:
    """Convert a CAD file, inferring the format from the destination when omitted."""
    input_file = Path(input_file)
    input_ext = input_file.suffix[1:].lower()
    if input_ext not in SUPPORTED_EXTS:
        raise ZooMCPException("The provided input path does not have a valid extension")
    destination = _resolve_export_destination(export_path, export_format)
    logger.info("Converting %s to %s", input_file.resolve(), destination.format)

    async with aiofiles.open(input_file, "rb") as inp:
        data = await inp.read()

    async with _new_zoo_client() as client:
        export_response = await client.file.create_file_conversion(
            src_format=FileImportFormat(_normalize_ext(input_ext)),
            output_format=destination.format,
            body=data,
        )
        export_response = await _resolve_file_api_call(
            client,
            export_response,
            FileConversion,
            "convert file",
        )

    if not export_response.outputs:
        raise ZooMCPException("File conversion returned no files")

    return await destination.write(next(iter(export_response.outputs.values())))


@dataclass
class KclExecutionStage:
    status: Literal["succeeded", "failed", "not_run"]
    message: str
    diagnostics: dict[str, list[str]] = field(default_factory=dict)
    error_family: str | None = None


KclPhysicalProperty: TypeAlias = Literal[
    "volume",
    "mass",
    "surface_area",
    "center_of_mass",
    "bounding_box",
]
KclInspectionStatus: TypeAlias = Literal[
    "not_requested", "not_run", "succeeded", "partial", "failed"
]


@dataclass(frozen=True)
class KclSnapshotRequest:
    views: tuple[str | kcl.CameraLookAt, ...]
    padding: float = 0.1
    zoom: bool | None = None
    highlight_edges: bool = False
    max_image_dimension: int = 512


@dataclass(frozen=True)
class KclPhysicalPropertiesRequest:
    """Requested measurements and their output units. Mass also requires material density."""

    properties: tuple[KclPhysicalProperty, ...]
    unit_length: str = "mm"
    unit_mass: str = "g"
    unit_density: str | None = None
    density: float | None = None
    unit_area: str = "mm2"
    unit_volume: str = "mm3"


@dataclass
class KclExecutionInspection:
    sketch_constraints_status: KclInspectionStatus = "not_run"
    sketch_constraints: dict[str, object] | None = None
    rendered_snapshots_status: KclInspectionStatus = "not_requested"
    rendered_snapshot: bytes | None = field(default=None, repr=False)
    completed_snapshot_views: list[str] = field(default_factory=list)
    snapshot_errors: dict[str, str] = field(default_factory=dict)
    physical_analysis_status: KclInspectionStatus = "not_requested"
    physical_properties: dict[str, object] | None = None
    physical_property_errors: dict[str, str] = field(default_factory=dict)


@dataclass
class ResultZooExecuteKclLocal:
    ok: bool
    message: str
    mock_preflight: KclExecutionStage
    real_execution: KclExecutionStage
    inspection: KclExecutionInspection = field(
        default_factory=KclExecutionInspection, kw_only=True
    )


@dataclass
class ResultZooExecuteKclRemote(ResultZooExecuteKclLocal):
    path_artifact_graph: Path


ResultZooExecuteKcl: TypeAlias = ResultZooExecuteKclLocal | ResultZooExecuteKclRemote


@dataclass(frozen=True)
class KclExportRequest:
    format: Literal["fbx", "glb", "gltf", "iges", "obj", "ply", "sldprt", "step", "stl"]
    destination_dir: str


@dataclass
class KclExportResult:
    format: str
    destination_dir: str
    status: Literal["not_run", "succeeded", "failed"] = "not_run"
    files: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class ResultZooEvaluateKcl(ResultZooExecuteKclLocal):
    exports: list[KclExportResult] = field(default_factory=list)


@dataclass(slots=True)
class ExecutionStep:
    """One part of real execution. Snapshot batches are nested in snapshots."""

    name: str
    views: tuple[str, ...] = ()
    outcome: KclInspectionStatus | Literal["cancelled"] = "succeeded"
    elapsed_seconds: float = 0.0


@contextmanager
def _time_step(
    steps: list[ExecutionStep], name: str, views: tuple[str, ...] = ()
) -> Generator[ExecutionStep, None, None]:
    step = ExecutionStep(name, views)
    steps.append(step)
    start = monotonic()
    try:
        yield step
    except asyncio.CancelledError:
        step.outcome = "cancelled"
        raise
    except BaseException:
        step.outcome = "failed"
        raise
    finally:
        step.elapsed_seconds = monotonic() - start


@dataclass(frozen=True, slots=True)
class ExecutionStageEvent:
    """Stage timing and outcome, without source code or diagnostic details."""

    operation: str
    stage: Literal["mock_preflight", "real_execution"]
    outcome: Literal["succeeded", "failed", "not_run", "cancelled"]
    elapsed_seconds: float
    attempts: int
    error_family: str | None
    steps: tuple[ExecutionStep, ...] = field(default=(), hash=False)


_execution_stage_event_buffers: ContextVar[tuple[list[ExecutionStageEvent], ...]] = (
    ContextVar("execution_stage_event_buffers", default=())
)


@contextmanager
def capture_execution_stage_events(
    *,
    propagate: bool = False,
) -> Generator[list[ExecutionStageEvent], None, None]:
    """Collect stage events, including those emitted by child tasks.

    With propagate=True, enclosing captures receive each event as it is emitted.
    """
    events: list[ExecutionStageEvent] = []
    parents = _execution_stage_event_buffers.get() if propagate else ()
    token = _execution_stage_event_buffers.set((*parents, events))
    try:
        yield events
    finally:
        _execution_stage_event_buffers.reset(token)


def _report_execution_stage_event(
    operation: str,
    stage: Literal["mock_preflight", "real_execution"],
    outcome: Literal["succeeded", "failed", "not_run", "cancelled"],
    started_at: float,
    attempts: int,
    error_family: str | None = None,
    steps: Collection[ExecutionStep] = (),
) -> None:
    elapsed = 0.0 if outcome == "not_run" else monotonic() - started_at
    event = ExecutionStageEvent(
        operation, stage, outcome, elapsed, attempts, error_family, tuple(steps)
    )
    for events in _execution_stage_event_buffers.get():
        events.append(event)
    logger.info(
        "KCL execution operation=%s stage=%s outcome=%s elapsed_seconds=%.3f "
        "attempts=%d error_family=%s",
        operation,
        stage,
        outcome,
        elapsed,
        attempts,
        error_family,
    )


@dataclass
class _ResolvedKclExecution:
    code: str | None
    path: str | None
    entrypoint: str
    files: dict[str, bytes]
    source_paths: dict[str, str] = field(default_factory=dict)
    source_root: Path = Path()

    def fingerprint(self) -> str:
        return CapturedKclProject(
            self.entrypoint, self.source_root, self.files
        ).fingerprint()

    def source_report(self, report: str) -> str:
        for captured, original in self.source_paths.items():
            report = report.replace(captured, original)
        return report

    def remap_diagnostics(self, stage: KclExecutionStage) -> None:
        stage.diagnostics = {
            severity: [self.source_report(report) for report in reports]
            for severity, reports in stage.diagnostics.items()
        }


def _capture_execution_project(
    path: Path | str | CapturedKclProject, destination: Path
) -> _ResolvedKclExecution:
    project = path if isinstance(path, CapturedKclProject) else load_kcl_project(path)
    for name, contents in project.files.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents)
    source_paths = {}
    for captured_root in (destination, destination.resolve()):
        for captured, original in (
            (str(captured_root) + os.sep, str(project.source_root) + os.sep),
            (captured_root.as_posix() + "/", project.source_root.as_posix() + "/"),
        ):
            source_paths[captured] = original
            # KclError renders reports inside a repr, escaping Windows separators.
            source_paths[repr(captured)[1:-1]] = repr(original)[1:-1]
    return _ResolvedKclExecution(
        None,
        str(destination / project.entrypoint),
        project.entrypoint,
        project.files,
        source_paths,
        project.source_root,
    )


@asynccontextmanager
async def _resolve_kcl_execution(
    kcl_code: str | None,
    kcl_path: Path | str | None,
    *,
    captured_project: CapturedKclProject | None = None,
) -> AsyncGenerator[_ResolvedKclExecution, None]:
    """Capture input once and retain it through mock, real execution, and retries."""
    _check_kcl_code_or_path(kcl_code, kcl_path)
    if kcl_code:
        check_inline_imports(kcl_code)
        yield _ResolvedKclExecution(
            kcl_code,
            None,
            "main.kcl",
            {"main.kcl": kcl_code.encode()},
        )
        return

    assert kcl_path is not None
    with TemporaryDirectory(prefix="zoo-mcp-preflight-") as directory:
        pending = asyncio.create_task(
            asyncio.to_thread(
                _capture_execution_project,
                captured_project if captured_project is not None else kcl_path,
                Path(directory),
            )
        )
        try:
            resolved = await asyncio.shield(pending)
        except asyncio.CancelledError as cancellation:
            # A filesystem worker cannot be cancelled. Let it finish before the
            # temporary directory is removed so it cannot recreate leaked files.
            try:
                await pending
            finally:
                raise cancellation
        yield resolved


async def _mock_execution_stage(
    kcl_code: str | None,
    kcl_path: Path | str | None,
) -> tuple[KclExecutionStage, kcl.ExecOutcome]:
    if kcl_code:
        outcome = await kcl.mock_execute_code(kcl_code)
    else:
        outcome = await kcl.mock_execute(str(kcl_path))
    issues = _format_execution_issues(outcome, mock=True)
    failed = "fatal" in issues or "error" in issues
    stage = KclExecutionStage(
        status="failed" if failed else "succeeded",
        message=(
            "Mock preflight failed"
            if failed
            else "Mock preflight succeeded with diagnostics"
            if issues
            else "KCL code mock executed successfully"
        ),
        diagnostics=issues,
        error_family="CompilationIssue" if failed else None,
    )
    return stage, outcome


def _render_sketch_png(
    outcome: kcl.ExecOutcome | kcl.KclError,
    sketch_name: str,
    instance_index: int | None,
    *,
    error_text: str | None = None,
) -> bytes:
    try:
        return bytes(
            outcome.render_sketch_png(sketch_name, instance_index=instance_index)
        )
    except Exception as render_error:
        if isinstance(outcome, kcl.KclError):
            raise ZooMCPException(
                f"{error_text or str(outcome)}\nSketch recovery failed: {render_error}"
            ) from outcome
        raise


def _execution_result_message(stage: KclExecutionStage) -> str:
    return (
        _execution_issues_message(stage.diagnostics)
        if stage.diagnostics
        else stage.message
    )


def _new_execution_inspection(
    snapshot_request: KclSnapshotRequest | None,
    physical_properties_request: KclPhysicalPropertiesRequest | None,
) -> KclExecutionInspection:
    return KclExecutionInspection(
        rendered_snapshots_status=(
            "not_run" if snapshot_request is not None else "not_requested"
        ),
        physical_analysis_status=(
            "not_run" if physical_properties_request is not None else "not_requested"
        ),
    )


def _validate_execution_inspection_requests(
    snapshot_request: KclSnapshotRequest | None,
    physical_properties_request: KclPhysicalPropertiesRequest | None,
) -> None:
    if snapshot_request is not None:
        if not 1 <= len(snapshot_request.views) <= 4:
            raise ValueError(
                "snapshot requests must contain between one and four views"
            )
        if snapshot_request.max_image_dimension <= 0:
            raise ValueError("max_image_dimension must be positive")
        unknown_views = [
            view
            for view in snapshot_request.views
            if isinstance(view, str) and view not in CameraView.views.value
        ]
        if unknown_views:
            raise ValueError(f"Unknown snapshot views: {unknown_views}")
        if snapshot_request.zoom is False and any(
            isinstance(view, str) for view in snapshot_request.views
        ):
            raise ValueError("Named snapshot views require zoom-to-fit")

    if physical_properties_request is None:
        return
    if not physical_properties_request.properties:
        raise ValueError("physical properties must not be empty")
    unknown_properties = set(physical_properties_request.properties) - {
        "volume",
        "mass",
        "surface_area",
        "center_of_mass",
        "bounding_box",
    }
    if unknown_properties:
        raise ValueError(f"Unknown physical properties: {sorted(unknown_properties)}")
    if "mass" in physical_properties_request.properties:
        if physical_properties_request.density is None:
            raise ValueError("density is required when requesting mass")
        if physical_properties_request.unit_density is None:
            raise ValueError("unit_density is required when requesting mass")

    for property_name in physical_properties_request.properties:
        if property_name in {"center_of_mass", "bounding_box"}:
            _parse_unit(
                physical_properties_request.unit_length,
                UNIT_LENGTH_MAP,
                "unit_length",
            )
        elif property_name == "volume":
            _parse_unit(
                physical_properties_request.unit_volume,
                UNIT_VOLUME_MAP,
                "unit_volume",
            )
        elif property_name == "surface_area":
            _parse_unit(
                physical_properties_request.unit_area,
                UNIT_AREA_MAP,
                "unit_area",
            )
        elif property_name == "mass":
            assert physical_properties_request.unit_density is not None
            _parse_unit(
                physical_properties_request.unit_mass,
                UNIT_MASS_MAP,
                "unit_mass",
            )
            _parse_unit(
                physical_properties_request.unit_density,
                UNIT_DENSITY_MAP,
                "unit_density",
            )


async def _collect_session_snapshots(
    session: kcl.KclSession,
    request: KclSnapshotRequest,
    inspection: KclExecutionInspection,
    steps: list[ExecutionStep],
) -> None:
    # Each snapshots() call initializes and tears down CPU graphics. Batch
    # compatible views, retaining their original positions for the collage.
    batches: dict[bool, list[tuple[int, str, kcl.SnapshotOptions]]] = {}
    for index, view in enumerate(request.views):
        named = isinstance(view, str)
        view_name = view if isinstance(view, str) else f"custom_{index + 1}"
        options = kcl.SnapshotOptions(
            camera=(
                CameraView.to_kcl_camera(CameraView.views.value[view])
                if isinstance(view, str)
                else view
            ),
            padding=request.padding,
        )
        zoom = named if request.zoom is None else request.zoom
        batches.setdefault(zoom, []).append((index, view_name, options))

    completed: dict[int, tuple[str, bytes]] = {}

    async def capture(
        views: list[tuple[int, str, kcl.SnapshotOptions]], zoom: bool
    ) -> None:
        try:
            with _time_step(
                steps, "snapshot_batch", tuple(name for _, name, _ in views)
            ):
                rendered = await session.snapshots(
                    kcl.ImageFormat.Jpeg,
                    [options for _, _, options in views],
                    zoom=zoom,
                )
                if not rendered:
                    raise ZooMCPException("snapshot returned no image")
                if len(rendered) != len(views):
                    raise ZooMCPException(
                        f"snapshot returned {len(rendered)} images for {len(views)} views"
                    )
                images = [bytes(image) for image in rendered]
        except Exception as error:
            if len(views) > 1:
                # The bindings discard partial images when a batch fails.
                # Isolate failures so other views can still be returned.
                for view in views:
                    await capture([view], zoom)
            else:
                inspection.snapshot_errors[views[0][1]] = str(error)
        else:
            for (index, view_name, _), image in zip(views, images, strict=True):
                completed[index] = (view_name, image)

    for zoom, views in batches.items():
        await capture(views, zoom)

    images: list[bytes] = []
    for index in sorted(completed):
        view_name, image = completed[index]
        inspection.completed_snapshot_views.append(view_name)
        images.append(image)

    if images:
        try:
            inspection.rendered_snapshot = await asyncio.to_thread(
                lambda: resize_image(
                    images[0] if len(images) == 1 else create_image_collage(images),
                    request.max_image_dimension,
                )
            )
        except Exception as error:
            inspection.snapshot_errors["post_processing"] = str(error)
            inspection.rendered_snapshots_status = "failed"
        else:
            inspection.rendered_snapshots_status = (
                "partial" if inspection.snapshot_errors else "succeeded"
            )
    else:
        inspection.rendered_snapshots_status = "failed"


def _physical_properties_request(
    options: KclPhysicalPropertiesRequest,
) -> kcl.PhysicalPropertiesRequest:
    request = kcl.PhysicalPropertiesRequest()
    for property_name in options.properties:
        if property_name == "volume":
            request.set_volume(
                _parse_unit(options.unit_volume, UNIT_VOLUME_MAP, "unit_volume")
            )
        elif property_name == "surface_area":
            request.set_surface_area(
                _parse_unit(options.unit_area, UNIT_AREA_MAP, "unit_area")
            )
        elif property_name == "center_of_mass":
            request.set_center_of_mass(
                _parse_unit(options.unit_length, UNIT_LENGTH_MAP, "unit_length")
            )
        elif property_name == "bounding_box":
            request.set_bounding_box(
                _parse_unit(options.unit_length, UNIT_LENGTH_MAP, "unit_length")
            )
        else:
            assert options.density is not None
            assert options.unit_density is not None
            request.set_mass(
                output_unit=_parse_unit(options.unit_mass, UNIT_MASS_MAP, "unit_mass"),
                material_density=options.density,
                material_density_unit=_parse_unit(
                    options.unit_density,
                    UNIT_DENSITY_MAP,
                    "unit_density",
                ),
            )
    return request


def _physical_property_value(
    property_name: KclPhysicalProperty,
    response: kcl.PhysicalPropertiesResponse,
    options: KclPhysicalPropertiesRequest,
) -> object:
    if property_name == "volume":
        return {"value": response.get_volume(), "unit": options.unit_volume}
    if property_name == "mass":
        return {"value": response.get_mass(), "unit": options.unit_mass}
    if property_name == "surface_area":
        return {"value": response.get_surface_area(), "unit": options.unit_area}
    if property_name == "center_of_mass":
        center = response.get_center_of_mass()
        return {
            "value": {"x": center.x, "y": center.y, "z": center.z},
            "unit": options.unit_length,
        }
    bounding_box = response.get_bounding_box()
    center = bounding_box.get_center()
    dimensions = bounding_box.get_dimensions()
    return {
        "center": {"x": center.x, "y": center.y, "z": center.z},
        "dimensions": {
            "x": dimensions.x,
            "y": dimensions.y,
            "z": dimensions.z,
        },
        "unit": options.unit_length,
    }


async def _collect_session_physical_properties(
    session: kcl.KclSession,
    request: KclPhysicalPropertiesRequest,
    inspection: KclExecutionInspection,
) -> None:
    values: dict[str, object] = {}
    try:
        response = await session.measure(_physical_properties_request(request))
    except Exception as error:
        inspection.physical_property_errors = {
            property_name: str(error) for property_name in request.properties
        }
        inspection.physical_analysis_status = "failed"
        return

    for property_name in request.properties:
        try:
            values[property_name] = _physical_property_value(
                property_name, response, request
            )
        except Exception as error:
            inspection.physical_property_errors[property_name] = str(error)

    inspection.physical_properties = values or None
    if values:
        inspection.physical_analysis_status = (
            "partial" if inspection.physical_property_errors else "succeeded"
        )
    else:
        inspection.physical_analysis_status = "failed"


def _prepare_evaluation_exports(
    requests: list[KclExportRequest],
) -> list[KclExportResult]:
    """Check every request before creating output directories or using the engine."""
    results: list[KclExportResult] = []
    destinations: set[Path] = set()
    for request in requests:
        if (
            request.format != "sldprt"
            and request.format not in KCLExportFormat.formats.value
        ):
            raise ValueError(f"Unsupported export format: {request.format}")
        if not request.destination_dir.strip():
            raise ValueError("Export destination_dir must not be empty")
        destination = Path(request.destination_dir).expanduser().resolve()
        # Formats can emit identically named companion files. Keep each bundle
        # isolated instead of silently overwriting another requested output.
        if any(
            destination == prior
            or destination in prior.parents
            or prior in destination.parents
            for prior in destinations
        ):
            raise ValueError("Exports require separate, non-overlapping directories")
        destinations.add(destination)
        results.append(KclExportResult(request.format, str(destination)))
    for result in results:
        destination = Path(result.destination_dir)
        destination.mkdir(parents=True, exist_ok=True)
        # Actually check writability, including ACLs, before paying for execution.
        with NamedTemporaryFile(dir=destination, prefix=".zoo-export-"):
            pass
    return results


def _write_evaluation_export(files: list[kcl.RawFile], destination: Path) -> list[str]:
    """Preserve bundle filenames; reject unsafe or colliding paths before writing."""
    if not files:
        raise ValueError("Export returned no files")
    targets: list[Path] = []
    for file in files:
        name = file.name
        relative = PurePosixPath(name)
        if (
            not name
            or "\\" in name
            or "\x00" in name
            or relative.is_absolute()
            or PureWindowsPath(name).drive
            or any(part in {"", ".", ".."} for part in name.split("/"))
        ):
            raise ValueError(f"Unsafe export filename: {name!r}")
        target = destination.joinpath(*relative.parts)
        # Reject symlinks even when they currently resolve inside the destination.
        # This also prevents two returned names from aliasing the same file.
        if any(path.is_symlink() for path in (target, *target.parents)):
            raise ValueError(f"Export path contains a symlink: {name!r}")
        if not target.resolve().is_relative_to(destination):
            raise ValueError(f"Export path escapes destination: {name!r}")
        if target.exists():
            raise ValueError(f"Export file already exists: {target}")
        if any(
            target == prior or target in prior.parents or prior in target.parents
            for prior in targets
        ):
            raise ValueError(f"Conflicting export filename: {name!r}")
        targets.append(target)
    written: list[Path] = []
    try:
        for target, file in zip(targets, files, strict=True):
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as output:
                written.append(target)
                output.write(bytes(file.contents))
    except BaseException:
        # Do not leave a partial bundle that appears usable on a subsequent call.
        for target in written:
            target.unlink(missing_ok=True)
        raise
    return [str(target) for target in targets]


async def _collect_session_exports(
    session: kcl.KclSession, exports: list[KclExportResult]
) -> None:
    for result in exports:
        try:
            if result.format == "sldprt":
                files = await session.export_sldprt()
            else:
                files = await session.export(
                    KCLExportFormat.formats.value[result.format]
                )
            # A cancelled thread must finish before the caller closes its scope;
            # otherwise it could still be writing after cancellation is reported.
            pending = asyncio.create_task(
                asyncio.to_thread(
                    _write_evaluation_export, files, Path(result.destination_dir)
                )
            )
            try:
                result.files = await asyncio.shield(pending)
            except asyncio.CancelledError as cancellation:
                try:
                    await pending
                finally:
                    raise cancellation
            result.status = "succeeded"
        except Exception as error:
            result.status = "failed"
            message = (
                error.args[0]
                if isinstance(error, kcl.KclError) and error.args
                else None
            )
            result.error = message if isinstance(message, str) else str(error)


async def _execute_kcl_with_preflight(
    kcl_code: str | None,
    kcl_path: Path | str | None,
    session_id: str | None,
    *,
    operation: str,
    final_preview: FinalPreview | None = None,
    progressive_preview: ProgressivePreview | None = None,
    snapshot_request: KclSnapshotRequest | None = None,
    physical_properties_request: KclPhysicalPropertiesRequest | None = None,
    exports: list[KclExportResult] | None = None,
) -> ResultZooExecuteKcl:
    if session_id is not None and (
        snapshot_request is not None
        or physical_properties_request is not None
        or exports
    ):
        raise ValueError(
            "snapshot and physical-property outputs are only available for local execution"
        )
    _validate_execution_inspection_requests(
        snapshot_request, physical_properties_request
    )
    inspection = _new_execution_inspection(
        snapshot_request, physical_properties_request
    )
    mock = KclExecutionStage("not_run", "Mock preflight has not run")
    real = KclExecutionStage("not_run", "Real execution was not started")
    stage: Literal["mock_preflight", "real_execution"] = "mock_preflight"
    reuse = current_sketch_execution()
    if reuse is not None:
        # Explicit execution always validates afresh, including failed attempts.
        reuse.execution = None
        reuse.reused = False
    started_at = monotonic()
    attempts = 0
    steps: list[ExecutionStep] = []
    resolved: _ResolvedKclExecution | None = None
    try:
        async with _resolve_kcl_execution(kcl_code, kcl_path) as resolved:
            attempts = 1
            mock, mock_outcome = await _mock_execution_stage(
                resolved.code, resolved.path
            )
            resolved.remap_diagnostics(mock)
            _report_execution_stage_event(
                operation,
                stage,
                mock.status,
                started_at,
                attempts,
                "CompilationIssue" if mock.status == "failed" else None,
            )
            if mock.status == "failed":
                if reuse is not None and session_id is None:
                    reuse.retain(resolved.fingerprint(), stage, mock_outcome)
                _report_execution_stage_event(
                    operation,
                    "real_execution",
                    "not_run",
                    started_at,
                    0,
                )
                return ResultZooExecuteKclLocal(
                    False,
                    _execution_result_message(mock),
                    mock,
                    real,
                    inspection=inspection,
                )
            del mock_outcome

            stage = "real_execution"
            started_at = monotonic()
            attempts = 0
            artifact_graph: Path | None = None
            if session_id is not None:
                attempts = 1
                artifact_graph = await _execute_resolved_kcl_project(
                    session_id,
                    resolved.entrypoint,
                    [
                        {"path": name, "contents": list(contents)}
                        for name, contents in resolved.files.items()
                    ],
                )
                real = KclExecutionStage(
                    "succeeded",
                    "KCL code executed successfully in the modeling session. "
                    "Real-execution diagnostics are not reported for session runs; "
                    "mock-preflight diagnostics are available in mock_preflight.",
                )
            else:

                async def execute_session() -> kcl.KclSession:
                    nonlocal attempts
                    attempts += 1
                    return await _open_kcl_session(
                        resolved.code,
                        resolved.path,
                        highlight_edges=snapshot_request.highlight_edges
                        if snapshot_request is not None
                        else None,
                        video_res_width=MODELING_VIDEO_RESOLUTION,
                        video_res_height=MODELING_VIDEO_RESOLUTION,
                        **(
                            {"progressive_preview": progressive_preview}
                            if progressive_preview
                            else {}
                        ),
                    )

                with _time_step(steps, "kcl_session"):
                    session = await _execute_with_retries(
                        execute_session, _operation=operation
                    )
                try:
                    outcome = session.outcome
                    if reuse is not None:
                        reuse.retain(resolved.fingerprint(), stage, outcome)
                    with _time_step(steps, "sketch_constraints") as step:
                        constraint_report = outcome.sketch_constraint_report()
                        inspection.sketch_constraints = (
                            _format_session_constraint_report(
                                constraint_report, resolved
                            )
                        )
                        inspection.sketch_constraints_status = (
                            "succeeded" if constraint_report.is_complete else "partial"
                        )
                        step.outcome = inspection.sketch_constraints_status
                    issues = _format_execution_issues(outcome)
                    if "fatal" not in issues and "error" not in issues:
                        if snapshot_request is not None:
                            with _time_step(steps, "snapshots") as step:
                                await _collect_session_snapshots(
                                    session, snapshot_request, inspection, steps
                                )
                                step.outcome = inspection.rendered_snapshots_status
                        if physical_properties_request is not None:
                            with _time_step(steps, "physical_analysis") as step:
                                await _collect_session_physical_properties(
                                    session, physical_properties_request, inspection
                                )
                                step.outcome = inspection.physical_analysis_status
                        preview_export = getattr(session, "preview_export", None)
                        if final_preview is not None and preview_export is not None:
                            try:
                                await final_preview(preview_export)
                            except Exception:
                                # A display failure must never retry the underlying execution.
                                logger.warning("3DM preview unavailable", exc_info=True)
                        if exports:
                            await _collect_session_exports(session, exports)
                finally:
                    with _time_step(steps, "session_close"):
                        await session.close()

                has_blocking_issues = "fatal" in issues or "error" in issues
                real = KclExecutionStage(
                    "failed" if has_blocking_issues else "succeeded",
                    "KCL code executed with diagnostics"
                    if issues
                    else "KCL code executed successfully",
                    issues,
                    "CompilationIssue" if has_blocking_issues else None,
                )
                resolved.remap_diagnostics(real)
            _report_execution_stage_event(
                operation,
                stage,
                real.status,
                started_at,
                attempts,
                real.error_family,
                steps,
            )
            if artifact_graph is not None:
                return ResultZooExecuteKclRemote(
                    True,
                    real.message,
                    mock,
                    real,
                    artifact_graph,
                    inspection=inspection,
                )
            return ResultZooExecuteKclLocal(
                real.status == "succeeded",
                _execution_result_message(real),
                mock,
                real,
                inspection=inspection,
            )
    except asyncio.CancelledError:
        if reuse is not None:
            reuse.execution = None
        _report_execution_stage_event(
            operation,
            stage,
            "cancelled",
            started_at,
            attempts,
            steps=steps,
        )
        raise
    except kcl.PanicException as panic:
        # PyO3 panics bypass Exception. Report the timings and let the caller
        # handle the original panic.
        _report_execution_stage_event(
            operation,
            stage,
            "failed",
            started_at,
            attempts,
            type(panic).__name__,
            steps,
        )
        if stage == "mock_preflight":
            _report_execution_stage_event(
                operation, "real_execution", "not_run", started_at, 0
            )
        raise
    except Exception as error:
        detail = resolved.source_report(str(error)) if resolved else str(error)
        if (
            isinstance(error, kcl.KclError)
            and reuse is not None
            and resolved is not None
            and session_id is None
        ):
            reuse.retain(resolved.fingerprint(), stage, error, error_text=detail)
        error_family = _execution_error_family(error)
        _report_execution_stage_event(
            operation,
            stage,
            "failed",
            started_at,
            attempts,
            error_family,
            steps,
        )
        if stage == "mock_preflight":
            mock = KclExecutionStage(
                "failed", "Mock preflight failed", {"error": [detail]}, error_family
            )
            _report_execution_stage_event(
                operation,
                "real_execution",
                "not_run",
                started_at,
                0,
            )
            return ResultZooExecuteKclLocal(
                False,
                f"Failed to mock execute KCL code: {detail}",
                mock,
                real,
                inspection=inspection,
            )
        constraint_report = getattr(error, "sketch_constraint_report", None)
        if constraint_report is not None:
            inspection.sketch_constraints = _format_session_constraint_report(
                constraint_report, resolved
            )
            inspection.sketch_constraints_status = "partial"
        else:
            inspection.sketch_constraints_status = "failed"
        real = KclExecutionStage(
            "failed", "Real execution failed", {"error": [detail]}, error_family
        )
        return ResultZooExecuteKclLocal(
            False,
            f"Failed to execute KCL code: {detail}",
            mock,
            real,
            inspection=inspection,
        )


@api_operation
async def zoo_evaluate_kcl(
    kcl_code: str | None = None,
    kcl_path: Path | str | None = None,
    *,
    final_preview: FinalPreview | None = None,
    progressive_preview: ProgressivePreview | None = None,
    snapshot_request: KclSnapshotRequest | None = None,
    physical_properties_request: KclPhysicalPropertiesRequest | None = None,
    exports: list[KclExportRequest] | None = None,
) -> ResultZooEvaluateKcl:
    """Execute once, inspect and export requested outputs, then close the session.

    ok describes execution; each requested output has its own status. Output
    failures never trigger a new execution. Export directories are created when
    needed; existing files are never overwritten.
    """
    if (kcl_code is None) == (kcl_path is None):
        raise ValueError("Provide exactly one of kcl_code or kcl_path")
    _validate_execution_inspection_requests(
        snapshot_request, physical_properties_request
    )
    export_results: list[KclExportResult] = []
    if exports:
        pending = asyncio.create_task(
            asyncio.to_thread(_prepare_evaluation_exports, exports)
        )
        try:
            export_results = await asyncio.shield(pending)
        except asyncio.CancelledError as cancellation:
            try:
                await pending
            finally:
                raise cancellation
    result = await _execute_kcl_with_preflight(
        kcl_code,
        kcl_path,
        None,
        operation="evaluate_kcl",
        final_preview=final_preview,
        progressive_preview=progressive_preview,
        snapshot_request=snapshot_request,
        physical_properties_request=physical_properties_request,
        exports=export_results,
    )
    return ResultZooEvaluateKcl(
        result.ok,
        result.message,
        result.mock_preflight,
        result.real_execution,
        inspection=result.inspection,
        exports=export_results,
    )


@api_operation
async def zoo_execute_kcl(
    kcl_code: str | None = None,
    kcl_path: Path | str | None = None,
    session_id: str | None = None,
    *,
    snapshot_request: KclSnapshotRequest | None = None,
    physical_properties_request: KclPhysicalPropertiesRequest | None = None,
) -> ResultZooExecuteKcl:
    """Execute KCL code given a string of KCL code or a path to a KCL project. Either kcl_code or kcl_path must be provided. If kcl_path is provided, it should point to a .kcl file or a directory containing a main.kcl file.

    Args:
        kcl_code (str | None): Self-contained KCL code. Standard-library imports are allowed; filesystem imports require kcl_path.
        kcl_path (Path | str | None): KCL path, the path should point to a .kcl file or a directory containing a main.kcl file.
        session_id (str | None): An open modeling session in which to execute the KCL.
        snapshot_request: Optional views to render from the local real-execution session.
        physical_properties_request: Optional properties to measure from that same session.

    Returns:
        ResultZooExecuteKcl: Separate mock-preflight and real-execution outcomes.
        Mock errors block real execution; warnings are retained and allow it.
        Session successes include the artifact graph's temporary JSON file path.
        Transient local real-execution failures retry the same captured input
        without repeating preflight.
        Local execution includes a full sketch-constraint report, or the partial
        report retained by KclError. Requested snapshots and physical properties
        are collected serially before the real-execution session closes.
    """
    return await _execute_kcl_with_preflight(
        kcl_code,
        kcl_path,
        session_id,
        operation="execute_kcl",
        snapshot_request=snapshot_request,
        physical_properties_request=physical_properties_request,
    )


@api_operation
async def zoo_export_kcl(
    kcl_code: str | None = None,
    kcl_path: Path | str | None = None,
    export_path: Path | str | None = None,
    export_format: kcl.FileExportFormat | str | None = None,
) -> Path:
    """Export KCL to a CAD file, inferring the format from the destination when omitted."""
    _check_kcl_code_or_path(kcl_code, kcl_path)

    if isinstance(export_format, kcl.FileExportFormat):
        # The native bindings expose FileExportFormat.Step without a .name attribute.
        destination = _resolve_export_destination(
            export_path, str(export_format).rsplit(".", 1)[-1]
        )
        fmt = export_format
    else:
        destination = _resolve_export_destination(export_path, export_format)
        fmt = KCLExportFormat.formats.value.get(destination.format.value)
        if fmt is None:
            raise ZooMCPException(
                f"Unsupported KCL export format '{destination.format}'"
            )

    async def export(session: kcl.KclSession) -> list[kcl.RawFile]:
        return await session.export(fmt)

    files = await _execute_kcl_with_retries(
        export, kcl_code, kcl_path, _operation="export_kcl"
    )
    if not files:
        raise ZooMCPException("KCL export returned no files")
    return await destination.write(bytes(files[0].contents))


async def zoo_format_kcl(
    kcl_code: str | None,
    kcl_path: Path | str | None,
) -> str | None:
    """Format KCL given a string of KCL code or a path to a KCL project. Either kcl_code or kcl_path must be provided. If kcl_path is provided, it should point to a .kcl file or a directory containing .kcl files.

    Args:
        kcl_code (str | None): KCL code to format.
        kcl_path (Path | str | None): KCL path, the path should point to a .kcl file or a directory containing a main.kcl file.

    Returns:
        str | None: Returns the formatted kcl code if the kcl_code is used otherwise returns None, the KCL in the kcl_path will be formatted in place
    """

    logger.info("Formatting the KCL")

    _check_kcl_code_or_path(kcl_code, kcl_path, require_main_file=False)

    try:
        if kcl_code:
            formatted_code = kcl.format(kcl_code)
            return formatted_code
        else:
            # _check_kcl_code_or_path ensures kcl_path is valid when kcl_code is None
            assert kcl_path is not None
            path = Path(kcl_path)
            if path.is_file():
                code = path.read_text()
                formatted = kcl.format(code)
                path.write_text(formatted)
            else:
                await kcl.format_dir(str(kcl_path))
            return None
    except Exception as e:
        logger.error(e)
        raise ZooMCPException(f"Failed to format the KCL: {e}")


def zoo_lint_and_fix_kcl(
    kcl_code: str | None,
    kcl_path: Path | str | None,
) -> tuple[str | None, list[str]]:
    """Lint and fix KCL given a string of KCL code or a path to a KCL project. Either kcl_code or kcl_path must be provided. If kcl_path is provided, it should point to a .kcl file or a directory containing .kcl files.

    Args:
        kcl_code (str | None): KCL code to lint and fix.
        kcl_path (Path | str | None): KCL path, the path should point to a .kcl file or a directory containing a main.kcl file.

    Returns:
        tuple[str | None, list[str]]: If kcl_code is provided, it returns a tuple of the fixed kcl code and a list of unfixed lints.
                                      If kcl_path is provided, it returns None and a list of unfixed lints for each file in the project.
    """

    logger.info("Linting and fixing the KCL")

    _check_kcl_code_or_path(kcl_code, kcl_path, require_main_file=False)

    try:
        if kcl_code:
            linted_kcl = cast(
                "FixedLintsProtocol",
                kcl.lint_and_fix_families(
                    kcl_code,
                    [kcl.FindingFamily.Correctness, kcl.FindingFamily.Simplify],
                ),
            )
            if len(linted_kcl.unfixed_lints) > 0:
                unfixed_lints = [
                    f"{lint.description}, {lint.finding.description}"
                    for lint in linted_kcl.unfixed_lints
                ]
            else:
                unfixed_lints = ["All lints fixed"]
            return linted_kcl.new_code, unfixed_lints
        else:
            # _check_kcl_code_or_path ensures kcl_path is valid when kcl_code is None
            assert kcl_path is not None
            kcl_path_resolved = Path(kcl_path)
            unfixed_lints = []
            for kcl_file in kcl_path_resolved.rglob("*.kcl"):
                linted_kcl = cast(
                    "FixedLintsProtocol",
                    kcl.lint_and_fix_families(
                        kcl_file.read_text(),
                        [kcl.FindingFamily.Correctness, kcl.FindingFamily.Simplify],
                    ),
                )
                kcl_file.write_text(linted_kcl.new_code)
                if len(linted_kcl.unfixed_lints) > 0:
                    unfixed_lints.extend(
                        [
                            f"In file {kcl_file.name}, {lint.description}, {lint.finding.description}"
                            for lint in linted_kcl.unfixed_lints
                        ]
                    )
                else:
                    unfixed_lints.append(f"In file {kcl_file.name}, All lints fixed")
            return None, unfixed_lints
    except Exception as e:
        logger.error(e)
        raise ZooMCPException(f"Failed to lint and fix the KCL: {e}")


def _format_constraint_status(status: kcl.SketchConstraintStatus) -> dict:
    """Format a single SketchConstraintStatus into a dict."""
    return {
        "name": status.name,
        "instance_index": status.instance_index,
        "status": str(status.status).removeprefix("ConstraintKind."),
        "free_count": status.free_count,
        "conflict_count": status.conflict_count,
        "total_count": status.total_count,
    }


def _format_constraint_report(report: kcl.SketchConstraintReport) -> dict:
    """Format a SketchConstraintReport into a dict."""
    result: dict = {
        "fully_constrained": [
            _format_constraint_status(s) for s in report.fully_constrained
        ],
        "under_constrained": [
            _format_constraint_status(s) for s in report.under_constrained
        ],
        "over_constrained": [
            _format_constraint_status(s) for s in report.over_constrained
        ],
        "errors": [_format_constraint_status(s) for s in report.errors],
        "total_sketches": (
            len(report.fully_constrained)
            + len(report.under_constrained)
            + len(report.over_constrained)
            + len(report.errors)
        ),
        "kcl_executes_successfully": report.is_complete,
        "kcl_error": None,
    }
    if report.kcl_error is not None:
        result["kcl_error"] = {
            "phase": report.kcl_error.phase,
            "text": report.kcl_error.text,
        }
    return result


def _format_session_constraint_report(
    report: kcl.SketchConstraintReport,
    resolved: _ResolvedKclExecution | None,
) -> dict[str, object]:
    result = _format_constraint_report(report)
    remap = resolved.source_report if resolved is not None else lambda value: value
    result.update(
        warnings=[remap(value) for value in report.warnings],
        execution_errors=[remap(value) for value in report.execution_errors],
        execution_fatals=[remap(value) for value in report.execution_fatals],
    )
    kcl_error = result.get("kcl_error")
    if isinstance(kcl_error, dict) and isinstance(kcl_error.get("text"), str):
        kcl_error["text"] = remap(kcl_error["text"])
    return result


def _constraint_report_error_family(report: dict) -> str | None:
    """Classify an incomplete constraint report without exposing its message."""
    if report["kcl_executes_successfully"]:
        return None
    error = report["kcl_error"]
    if error is None:
        return "IncompleteConstraintReport"
    if error["phase"] == "parse":
        return "KclParseError"
    if error["phase"] == "execution":
        return "KclExecutionError"
    return "KclConstraintError"


@api_operation
async def zoo_get_sketch_constraint_status(
    kcl_code: str | None = None,
    kcl_path: Path | str | None = None,
) -> dict:
    """Execute KCL and return a report of sketch constraint status. Either kcl_code or kcl_path must be provided. If kcl_path is provided, it should point to a .kcl file or a directory containing a main.kcl file.

    Args:
        kcl_code (str | None): KCL code to check constraints for.
        kcl_path (Path | str | None): KCL path, the path should point to a .kcl file or a directory containing a main.kcl file.

    Returns:
        dict: A report grouping sketches by constraint status (fully_constrained, under_constrained, over_constrained, errors). Also includes kcl_executes_successfully and kcl_error; when KCL parse/execution fails, kcl_executes_successfully is False and kcl_error contains phase and text describing the failure.
    """

    logger.info("Getting sketch constraint status")

    _check_kcl_code_or_path(kcl_code, kcl_path)

    async def constraint_report() -> dict:
        try:
            session = await _open_kcl_session(kcl_code, kcl_path)
        except kcl.KclError as error:
            if error.is_retryable():
                raise
            if error.sketch_constraint_report is not None:
                return _format_constraint_report(error.sketch_constraint_report)
            # The session API attaches reports to execution errors, but parse
            # and language-version errors carry only their rendered diagnostic.
            return {
                "fully_constrained": [],
                "under_constrained": [],
                "over_constrained": [],
                "errors": [],
                "total_sketches": 0,
                "kcl_executes_successfully": False,
                "kcl_error": {"phase": "parse", "text": str(error)},
            }
        try:
            return _format_constraint_report(session.outcome.sketch_constraint_report())
        finally:
            await session.close()

    try:
        return await _execute_with_retries(
            constraint_report,
            _operation="get_sketch_constraint_status",
            _result_error_family=_constraint_report_error_family,
        )
    except Exception as e:
        logger.error(
            "Failed to get sketch constraint status (error_family=%s)",
            _execution_error_family(e),
        )
        raise ZooMCPException(f"Failed to get sketch constraint status: {e}")


@api_operation
async def zoo_visualize_sketch(
    sketch_name: str,
    kcl_code: str | None = None,
    kcl_path: Path | str | None = None,
    instance_index: int | None = None,
) -> bytes:
    """Render one named sketch, reusing caller-retained execution when unchanged.

    Native outcomes and execution errors can render completed sketches. Recovery
    uses the failed execution's retained geometry without rerunning or changing
    the source. A recovered PNG does not mean the whole project is valid.

    Args:
        sketch_name: Variable name of the sketch to render.
        kcl_code: KCL source code to execute.
        kcl_path: Path to a KCL file or project containing ``main.kcl``.
        instance_index: For duplicate names, zero-based creation order from a
            fresh constraint report for the same entrypoint and source.

    Returns:
        Raw PNG bytes for the requested sketch.
    """
    logger.info("Visualizing sketch %s", sketch_name)

    _check_kcl_code_or_path(kcl_code, kcl_path)

    if instance_index is not None and instance_index < 0:
        raise ZooMCPException("instance_index must be non-negative")

    reuse = current_sketch_execution()
    if reuse is not None:
        reuse.reused = False
    resolved: _ResolvedKclExecution | None = None

    async def execute(
        code: str | None, path: Path | str | None, fingerprint: str | None = None
    ) -> bytes:
        async def render(session: kcl.KclSession) -> bytes:
            outcome = session.outcome
            if reuse is not None and fingerprint is not None:
                reuse.retain(fingerprint, "real_execution", outcome)
            return _render_sketch_png(outcome, sketch_name, instance_index)

        try:
            return await _execute_kcl_with_retries(
                render, code, path, _operation="visualize_sketch"
            )
        except kcl.KclError as execution_error:
            detail = (
                resolved.source_report(str(execution_error))
                if resolved is not None
                else str(execution_error)
            )
            if reuse is not None and fingerprint is not None:
                reuse.retain(
                    fingerprint, "real_execution", execution_error, error_text=detail
                )
            png = _render_sketch_png(
                execution_error, sketch_name, instance_index, error_text=detail
            )
            logger.info(
                "Rendered retained sketch after failed KCL execution "
                "(error_family=%s); project execution remains unsuccessful",
                _execution_error_family(execution_error),
            )
            return png

    try:
        if reuse is not None:
            captured: CapturedKclProject | None = None
            try:
                if kcl_code:
                    check_inline_imports(kcl_code)
                    fingerprint = CapturedKclProject(
                        "main.kcl", Path(), {"main.kcl": kcl_code.encode()}
                    ).fingerprint()
                else:
                    assert kcl_path is not None
                    captured = await asyncio.to_thread(load_kcl_project, kcl_path)
                    fingerprint = captured.fingerprint()
            except (OSError, UnicodeError, ZooMCPException):
                # Preserve standalone execution for projects we cannot capture safely.
                reuse.execution = None
                reuse = None
            else:
                previous = reuse.execution
                if previous is not None and previous.fingerprint == fingerprint:
                    reuse.reused = True
                    return _render_sketch_png(
                        previous.outcome,
                        sketch_name,
                        instance_index,
                        error_text=previous.error_text,
                    )
                reuse.execution = None
                async with _resolve_kcl_execution(
                    kcl_code, kcl_path, captured_project=captured
                ) as resolved:
                    return await execute(resolved.code, resolved.path, fingerprint)
        return await execute(kcl_code, kcl_path)
    except asyncio.CancelledError:
        if reuse is not None:
            reuse.execution = None
        raise
    except Exception as e:
        logger.error(
            "Failed to visualize sketch (error_family=%s)",
            _execution_error_family(e),
        )
        detail = resolved.source_report(str(e)) if resolved is not None else str(e)
        raise ZooMCPException(f"Failed to visualize sketch: {detail}") from e


async def zoo_mock_execute_kcl(
    kcl_code: str | None = None,
    kcl_path: Path | str | None = None,
) -> tuple[bool, str]:
    """Mock execute KCL code given a string of KCL code or a path to a KCL project. Either kcl_code or kcl_path must be provided. If kcl_path is provided, it should point to a .kcl file or a directory containing a main.kcl file.

    Args:
        kcl_code (str | None): KCL code
        kcl_path (Path | str | None): KCL path, the path should point to a .kcl file or a directory containing a main.kcl file.

    Returns:
        tuple(bool, str): Returns ``False`` when execution aborts or reports an
        error/fatal compilation issue. Known mock-engine limitations are treated
        as warnings. Warning-only outcomes remain successful and include their
        rendered diagnostics in the message.
    """
    _check_kcl_code_or_path(kcl_code, kcl_path)

    try:
        result, _ = await _mock_execution_stage(kcl_code, kcl_path)
        return result.status == "succeeded", _execution_result_message(result)
    except Exception as e:
        logger.info(
            "Failed to mock execute KCL code (error_family=%s)",
            _execution_error_family(e),
        )
        return False, f"Failed to mock execute KCL code: {e}"


@dataclass
class FaceInfo:
    face_get_position: FaceGetPosition
    face_get_gradient: FaceGetGradient
    face_get_center: FaceGetCenter


async def _exec_kcl_project(
    ws: ClientConnection,
    entrypoint: str,
    files: list[dict[str, str | list[int]]],
) -> Path:
    """Execute a KCL project through the server-side websocket protocol."""
    graph = await _exec_kcl_graph(ws, entrypoint, files, _Deadline())
    with NamedTemporaryFile(
        mode="w", delete=False, suffix=".json", encoding="utf-8"
    ) as output:
        json.dump(graph, output)
        return Path(output.name)


async def _exec_kcl_graph(
    ws: ClientConnection,
    entrypoint: str,
    files: list[dict[str, str | list[int]]],
    deadline: _Deadline,
) -> dict:
    request_id = str(uuid4())
    request = {
        "type": "exec_kcl_project",
        "request_id": request_id,
        "project": {
            "entrypoint": entrypoint,
            "files": files,
        },
    }
    # Bounded by what is left of the whole call rather than per read, so the
    # frames skipped below cannot keep the loop alive indefinitely.
    await _send_modeling_frame(
        ws,
        json.dumps(request),
        deadline,
        "KCL project execution",
    )

    # This response is not represented in the generated SDK yet.
    while True:
        _, response = await _recv_modeling_raw_frame(
            ws, deadline, "KCL project execution"
        )
        if not isinstance(response, dict):
            continue
        if _skip_unrelated_modeling_failure(response, (request_id,)):
            continue
        if response.get("request_id") != request_id:
            continue
        if response.get("success") is not True:
            raise ZooMCPException("KCL project execution returned an invalid response")
        payload = response.get("resp", {})
        if payload.get("type") != "exec_kcl_project":
            continue

        result = payload.get("data", {}).get("result")
        if not isinstance(result, dict):
            raise ZooMCPException("KCL project execution returned no result")
        lowered_result = {str(key).lower(): value for key, value in result.items()}
        if "err" in lowered_result or "error" in lowered_result:
            error = lowered_result.get("err", lowered_result.get("error"))
            raise ZooMCPException(f"Failed to execute KCL project: {error}")

        success = lowered_result.get("ok")
        if not isinstance(success, dict):
            raise ZooMCPException("KCL project execution returned no success result")
        artifact_graph = success.get("artifact_graph")
        if not isinstance(artifact_graph, dict):
            raise ZooMCPException("KCL project execution returned no artifact graph")

        return artifact_graph


async def _interference_export(ws: ClientConnection, deadline: _Deadline) -> bytes:
    command_id = str(uuid4())
    command = {
        "type": "modeling_cmd_req",
        "cmd_id": command_id,
        "cmd": {
            "type": "export3d",
            "entity_ids": [],
            "format": {
                "type": "gltf",
                "storage": "embedded",
                "presentation": "compact",
                "include_uuids": True,
            },
        },
    }
    await _send_modeling_frame(ws, json.dumps(command), deadline, "glTF export")
    while True:
        raw, response = await _recv_modeling_raw_frame(ws, deadline, "glTF export")
        if response is None and isinstance(raw, bytes):
            response = msgpack.unpackb(raw, raw=False)
            if isinstance(response, dict) and isinstance(
                response.get("request_id"), bytes
            ):
                response["request_id"] = str(UUID(bytes=response["request_id"]))
        if not isinstance(response, dict) or _skip_unrelated_modeling_failure(
            response, (command_id,)
        ):
            continue
        if response.get("request_id") != command_id:
            continue
        payload = response.get("resp", {})
        if response.get("success") is not True or payload.get("type") != "export":
            raise ZooMCPException("Unexpected interference export response")
        files = payload["data"]["files"]
        if len(files) != 1 or not files[0]["name"].endswith(".gltf"):
            raise ZooMCPException("Expected one embedded glTF file")
        contents = files[0]["contents"]
        if isinstance(contents, str):
            return base64.b64decode(
                contents + "=" * (-len(contents) % 4), altchars=b"-_", validate=True
            )
        if isinstance(contents, (bytes, list)):
            return bytes(contents)
        raise ZooMCPException("Invalid glTF contents")


@api_operation
async def zoo_check_interference(
    path: Path | str,
    body_ids: list[str] | None = None,
    against_ids: list[str] | None = None,
    tolerance_mm: float = 0.001,
    expected_revision: str | None = None,
) -> dict:
    """Execute and export privately. Never replace or consume a modeling session."""
    if not Path(path).is_dir() and Path(path).suffix != ".kcl":
        raise ZooMCPException("Expected a KCL file or project directory")
    project = await asyncio.to_thread(load_kcl_project, path)
    if sum(map(len, project.files.values())) > MAX_BYTES:
        raise ZooMCPException("Project exceeds 64 MiB")
    if expected_revision is not None and expected_revision != project.fingerprint():
        raise ZooMCPException("Stale revision. Rerun on the current project.")
    deadline = _Deadline()
    try:
        async with asyncio.timeout(deadline.remaining):
            async with _new_zoo_client() as client:
                ws = await _open_modeling_websocket(client, max_size=2 * MAX_BYTES)
                try:
                    graph = await _exec_kcl_graph(
                        ws,
                        project.entrypoint,
                        [
                            {"path": name, "contents": list(data)}
                            for name, data in project.files.items()
                        ],
                        deadline,
                    )
                    gltf = await _interference_export(ws, deadline)
                finally:
                    await ws.close()
            return await asyncio.to_thread(
                analyze_interference,
                gltf,
                project=project,
                artifact_graph=graph,
                body_ids=body_ids,
                against_ids=against_ids,
                tolerance_mm=tolerance_mm,
                expected_revision=expected_revision,
            )
    except TimeoutError as error:
        raise _modeling_timeout(deadline, "interference analysis") from error


@dataclass
class _ModelingSession:
    session_id: str
    client: AsyncKittyCAD
    websocket: ClientConnection
    lock: asyncio.Lock
    artifact_graph_paths: set[Path] = field(default_factory=set)
    api_call_id: str | None = None
    websocket_upgrade_request_id: str | None = None
    graphics_enabled: bool = False
    idle_reader: asyncio.Task[None] | None = field(default=None, repr=False)


_active_modeling_session: ContextVar[_ModelingSession | None] = ContextVar(
    "active_modeling_session", default=None
)


def _record_session_event(session: _ModelingSession) -> None:
    record_api_call_event(
        "session",
        session.api_call_id,
        websocket_upgrade_request_id=session.websocket_upgrade_request_id,
        session_id=session.session_id,
    )


@contextmanager
def _capture_session_ids(session: _ModelingSession) -> Generator[None, None, None]:
    token = _active_modeling_session.set(session)
    _record_session_event(session)
    try:
        yield
    finally:
        _active_modeling_session.reset(token)


def _observe_modeling_frame(
    response: object, *, session: _ModelingSession | None = None
) -> None:
    """Read session metadata without consuming an extra frame or changing matching."""
    if session is None:
        session = _active_modeling_session.get()
    if session is None or not isinstance(response, dict):
        return
    payload = response.get("resp")
    if isinstance(payload, dict) and payload.get("type") == "modeling_session_data":
        data = payload.get("data")
        if isinstance(data, dict):
            session_data = data.get("session")
            if isinstance(session_data, dict):
                api_id = session_data.get("api_call_id")
                if isinstance(api_id, str) and api_id and api_id != session.api_call_id:
                    session.api_call_id = api_id
                    _record_session_event(session)


@dataclass
class _StartingModelingSession:
    """A claim on the single session slot while its websocket is connecting.

    A starter owns the slot only for as long as the slot still holds its own
    sentinel. Whoever removes it has canceled the start, so the starter closes
    the socket it opened instead of publishing it.
    """

    session_id: str


_modeling_session: _ModelingSession | _StartingModelingSession | None = None


async def _open_modeling_websocket(
    client: AsyncKittyCAD, *, max_size: int | None = None
) -> ClientConnection:
    """Open the async modeling transport using an async client's credentials.

    KittyCAD 1.5.0's generated ``AsyncModelingAPI.modeling_commands_ws``
    currently returns ``None`` and constructs a relative websocket URL. Keep
    connection setup here until that generated method is usable.
    """
    query = urlencode(
        {
            "fps": 30,
            "geometry_only": "true",
            "pool": "cpu",
            "post_effect": PostEffectType.SSAO,
            "show_grid": "false",
            "unlocked_framerate": "false",
            "video_res_height": MODELING_VIDEO_RESOLUTION,
            "video_res_width": MODELING_VIDEO_RESOLUTION,
            "webrtc": "false",
        }
    )
    url = f"{client.base_url.rstrip('/')}/ws/modeling/commands?{query}"
    parsed_url = urlsplit(url)
    if parsed_url.scheme == "https":
        websocket_scheme = "wss"
        websocket_ssl = client.verify_ssl
    elif parsed_url.scheme == "http":
        websocket_scheme = "ws"
        websocket_ssl = None
    else:
        raise ZooMCPException(f"Unsupported Zoo API URL scheme '{parsed_url.scheme}'")
    websocket_url = urlunsplit(parsed_url._replace(scheme=websocket_scheme))
    return await connect(
        websocket_url,
        additional_headers=client.get_headers(),
        close_timeout=120,
        max_size=max_size,
        ssl=websocket_ssl,
    )


async def _close_modeling_session(session: _ModelingSession) -> None:
    """Close one session's websocket, waiting for any in-flight command."""
    try:
        async with session.lock:
            await _stop_idle_modeling_reader(session)
            _record_session_event(session)
            await session.websocket.close()
    finally:
        try:
            await session.client.aclose()
        finally:
            _unlink_modeling_session_artifact_graphs(session)


def _abort_modeling_websocket(session: _ModelingSession) -> None:
    """Abort a socket immediately when awaiting its close isn't safe."""
    try:
        session.websocket.transport.abort()
    except Exception as error:
        logger.warning(
            "Failed to abort modeling session %s websocket: %s",
            session.session_id,
            error,
        )


async def _discard_modeling_websocket(
    session: _ModelingSession,
    *,
    abort: bool = False,
) -> None:
    """Close a session's websocket from inside its own command.

    Deliberately not _close_modeling_session: that waits on ``session.lock``,
    which the command calling this still holds, so it would deadlock.
    """
    await _stop_idle_modeling_reader(session)
    if abort:
        _abort_modeling_websocket(session)
        resources = (("async client", session.client.aclose),)
    else:
        resources = (
            ("websocket", session.websocket.close),
            ("async client", session.client.aclose),
        )

    for resource, close in resources:
        try:
            await close()
        except Exception as error:
            # The socket is being abandoned anyway; a failure closing it must not
            # replace the timeout the caller is about to see.
            logger.warning(
                "Failed to close modeling session %s %s: %s",
                session.session_id,
                resource,
                error,
            )


def _unlink_modeling_session_artifact_graphs(session: _ModelingSession) -> None:
    for path in session.artifact_graph_paths:
        path.unlink(missing_ok=True)
    session.artifact_graph_paths.clear()


async def _stop_idle_modeling_reader(session: _ModelingSession) -> None:
    reader, session.idle_reader = session.idle_reader, None
    if reader is not None and reader is not asyncio.current_task():
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)


def _start_idle_modeling_reader(session: _ModelingSession) -> None:
    session.idle_reader = asyncio.create_task(_read_idle_modeling_frames(session))


async def _read_idle_modeling_frames(session: _ModelingSession) -> None:
    """Drain unsolicited frames between commands, keeping pong processing live."""
    try:
        while _modeling_session is session:
            # A burst of buffered status frames must leave commands and
            # shutdown a chance to take ownership of the receiver.
            await asyncio.sleep(0)
            raw = await session.websocket.recv()
            try:
                response = json.loads(raw)
            except (TypeError, ValueError):
                pass
            else:
                _observe_modeling_frame(response, session=session)
    except (WebSocketException, OSError) as error:
        if _modeling_session is session:
            logger.info(
                "Modeling session %s disconnected while idle: %s",
                session.session_id,
                error,
            )
            _evict_modeling_session(session.session_id)
            await _discard_modeling_websocket(session, abort=True)
    finally:
        if session.idle_reader is asyncio.current_task():
            session.idle_reader = None


@api_operation
async def zoo_start_modeling_session() -> str:
    global _modeling_session

    session_id = str(uuid4())
    starting = _StartingModelingSession(session_id=session_id)
    if _modeling_session is not None:
        # Name the blocker so a caller that lost track of it, or that is
        # blocked by a start whose handshake is hung, can stop it.
        raise ZooMCPException(
            f"A modeling session is already open or starting "
            f"('{_modeling_session.session_id}'); "
            "stop it before starting another"
        )
    _modeling_session = starting

    client: AsyncKittyCAD | None = None
    try:
        client = _new_zoo_client()
        websocket = await _open_modeling_websocket(client)
    except BaseException as error:
        response = getattr(error, "response", None)
        record_api_call_event(
            "websocket",
            websocket_upgrade_request_id=_api_call_id_from_headers(
                getattr(response, "headers", None), upgrade=True
            ),
            session_id=session_id,
        )
        if _modeling_session is starting:
            _modeling_session = None
        if client is not None:
            try:
                await client.aclose()
            except Exception as error:
                logger.warning("Failed to close modeling client: %s", error)
        raise

    session = _ModelingSession(
        session_id=session_id,
        client=client,
        websocket=websocket,
        lock=asyncio.Lock(),
        websocket_upgrade_request_id=_api_call_id_from_headers(
            getattr(getattr(websocket, "response", None), "headers", None), upgrade=True
        ),
    )
    record_api_call_event(
        "websocket",
        websocket_upgrade_request_id=session.websocket_upgrade_request_id,
        session_id=session_id,
    )
    if _modeling_session is starting:
        _modeling_session = session
        _start_idle_modeling_reader(session)
        return session_id

    await websocket.close()
    await client.aclose()
    raise ZooMCPException("Modeling session start was canceled")


def zoo_get_modeling_sessions() -> list[str]:
    """Return the IDs of modeling sessions owned by this server process."""
    if not isinstance(_modeling_session, _ModelingSession):
        return []
    return [_modeling_session.session_id]


@api_operation
async def zoo_stop_modeling_session(session_id: str) -> None:
    global _modeling_session

    if _modeling_session is None or _modeling_session.session_id != session_id:
        raise ZooMCPException(f"Unknown modeling session '{session_id}'")
    session = _modeling_session
    _modeling_session = None

    if isinstance(session, _StartingModelingSession):
        logger.info("Canceled starting modeling session %s", session_id)
        return

    await _close_modeling_session(session)


@api_operation
async def zoo_stop_all_modeling_sessions() -> None:
    """Close the persistent modeling session, normally during server shutdown."""
    global _modeling_session

    session = _modeling_session
    _modeling_session = None

    if session is None:
        return
    if isinstance(session, _StartingModelingSession):
        # Its own starter closes the half-open socket; see zoo_start_modeling_session.
        return
    try:
        await _close_modeling_session(session)
    except Exception as error:
        logger.warning("Failed to close modeling session: %s", error)


def _abort_all_modeling_sessions() -> None:
    """Synchronously abandon a session during interpreter teardown.

    Async websocket and client objects belong to the server's event loop and
    cannot be awaited from the new loop an ``atexit`` hook would have to create.
    The normal lifespan shutdown remains responsible for graceful cleanup.
    """
    global _modeling_session

    session = _modeling_session
    _modeling_session = None
    if not isinstance(session, _ModelingSession):
        return

    try:
        if session.idle_reader is not None:
            with suppress(RuntimeError):
                session.idle_reader.cancel()
        _abort_modeling_websocket(session)
    finally:
        _unlink_modeling_session_artifact_graphs(session)


def _evict_modeling_session(session_id: str) -> None:
    """Drop a session whose websocket is no longer usable."""
    global _modeling_session

    if (
        isinstance(_modeling_session, _ModelingSession)
        and _modeling_session.session_id == session_id
    ):
        session = _modeling_session
        _modeling_session = None
    else:
        session = None

    if session is not None:
        _unlink_modeling_session_artifact_graphs(session)


# Allows external agents to reuse engine connections so the Zoo infrastructure
# isn't spinning up and down engines for each command, when many times the same
# engine scene has the same model.


@asynccontextmanager
async def _modeling_websocket(
    session_id: str,
) -> AsyncGenerator[ClientConnection, None]:
    active_session = _modeling_session
    if (
        not isinstance(active_session, _ModelingSession)
        or active_session.session_id != session_id
    ):
        raise ZooMCPException(f"Unknown modeling session '{session_id}'")
    session = active_session

    # Session state has no awaits around its reads and writes, while this lock
    # serializes commands that yield during websocket I/O.
    async with session.lock:
        try:
            await _stop_idle_modeling_reader(session)
            if _modeling_session is not session:
                raise ZooMCPException(f"Unknown modeling session '{session_id}'")
            with _capture_session_ids(session):
                yield session.websocket
        except ZooMCPTimeoutError:
            # The engine still owes a response to the command that gave up. Its
            # request_id no longer matches anything a later command waits for, so
            # the backlog would silently eat the next command's budget, and the
            # engine keeps working on the abandoned command either way. Drop the
            # session rather than hand it back.
            _evict_modeling_session(session_id)
            await _discard_modeling_websocket(session, abort=True)
            raise
        except asyncio.CancelledError:
            # A canceled send or receive can leave a command outstanding. Do not
            # hand that transport to a later call whose view of scene state may
            # no longer match the engine's.
            _evict_modeling_session(session_id)
            await _discard_modeling_websocket(session, abort=True)
            raise
        except (WebSocketException, OSError) as error:
            _evict_modeling_session(session_id)
            await _discard_modeling_websocket(session, abort=True)
            raise ZooMCPException(
                f"Modeling session '{session_id}' is no longer connected "
                f"({error}); start a new session"
            ) from error
        finally:
            if _modeling_session is session:
                _start_idle_modeling_reader(session)


@api_operation
async def zoo_exec_kcl_project(
    session_id: str,
    kcl_code: str | None = None,
    kcl_path: Path | str | None = None,
) -> ResultZooExecuteKcl:
    """Mock preflight a captured project, then execute it in a modeling session."""
    return await _execute_kcl_with_preflight(
        kcl_code,
        kcl_path,
        session_id,
        operation="exec_kcl_project",
    )


async def _execute_resolved_kcl_project(
    session_id: str,
    entrypoint: str,
    files: list[dict[str, str | list[int]]],
) -> Path:
    """Execute already-preflighted input and register its session artifact graph."""
    async with _modeling_websocket(session_id) as ws:
        path = await _exec_kcl_project(ws, entrypoint, files)
        if (
            not isinstance(_modeling_session, _ModelingSession)
            or _modeling_session.session_id != session_id
        ):
            path.unlink(missing_ok=True)
            raise ZooMCPException(f"Unknown modeling session '{session_id}'")
        _modeling_session.artifact_graph_paths.add(path)
        return path


@api_operation
async def zoo_face_info(
    face_id: UUID,
    session_id: str,
) -> FaceInfo:
    async with _modeling_websocket(session_id) as ws:
        # One budget covers all three requests and replies.
        deadline = _Deadline()
        cmd_id_face_get_position = uuid4()
        await _send_modeling_frame(
            ws,
            WebSocketRequest(
                OptionModelingCmdReq(
                    cmd=ModelingCmd(
                        OptionFaceGetPosition(
                            object_id=face_id,
                            uv=Point2d(x=0.5, y=0.5),
                        )
                    ),
                    cmd_id=cmd_id_face_get_position,
                )
            ).model_dump_json(exclude_none=True),
            deadline,
            "face info",
        )

        cmd_id_face_get_gradient = uuid4()
        await _send_modeling_frame(
            ws,
            WebSocketRequest(
                OptionModelingCmdReq(
                    cmd=ModelingCmd(
                        OptionFaceGetGradient(
                            object_id=face_id,
                            uv=Point2d(x=0.5, y=0.5),
                        )
                    ),
                    cmd_id=cmd_id_face_get_gradient,
                )
            ).model_dump_json(exclude_none=True),
            deadline,
            "face info",
        )

        cmd_id_face_get_center = uuid4()
        await _send_modeling_frame(
            ws,
            WebSocketRequest(
                OptionModelingCmdReq(
                    cmd=ModelingCmd(OptionFaceGetCenter(object_id=face_id)),
                    cmd_id=cmd_id_face_get_center,
                )
            ).model_dump_json(exclude_none=True),
            deadline,
            "face info",
        )

        face_get_position: FaceGetPosition | Literal[False] = False
        face_get_gradient: FaceGetGradient | Literal[False] = False
        face_get_center: FaceGetCenter | Literal[False] = False
        expected_ids = {
            cmd_id_face_get_position,
            cmd_id_face_get_gradient,
            cmd_id_face_get_center,
        }

        while (
            face_get_position is False
            or face_get_gradient is False
            or face_get_center is False
        ):
            message = await _recv_modeling_frame(
                ws, deadline, "face info", expected_ids
            )
            response = message.resp.root
            if not isinstance(response, OptionModeling):
                raise ZooMCPException("Received an unexpected websocket response")
            modeling_response = response.data.modeling_response.root

            if message.request_id == cmd_id_face_get_position:
                if not isinstance(modeling_response, ResponseFaceGetPosition):
                    raise ZooMCPException(
                        "Received an unexpected face position response"
                    )
                face_get_position = modeling_response.data
            elif message.request_id == cmd_id_face_get_gradient:
                if not isinstance(modeling_response, ResponseFaceGetGradient):
                    raise ZooMCPException(
                        "Received an unexpected face gradient response"
                    )
                face_get_gradient = modeling_response.data
            elif message.request_id == cmd_id_face_get_center:
                if not isinstance(modeling_response, ResponseFaceGetCenter):
                    raise ZooMCPException("Received an unexpected face center response")
                face_get_center = modeling_response.data

        return FaceInfo(
            face_get_position=face_get_position,
            face_get_gradient=face_get_gradient,
            face_get_center=face_get_center,
        )


_ModelingResponseT = TypeVar("_ModelingResponseT")


class _Deadline:
    """A monotonic wall-clock budget shared by websocket I/O in one tool call.

    Monotonic so a clock adjustment mid-import cannot extend or collapse the
    budget, and shared so that a multi-command call like a multiview snapshot
    is bounded as a whole rather than per command.
    """

    __slots__ = ("_started", "timeout")

    def __init__(self, timeout: float | None = None) -> None:
        # Read at call time, not bound as a default, so a deployment can lower
        # the budget under its own reconnect window.
        self.timeout = MODELING_COMMAND_TIMEOUT if timeout is None else timeout
        self._started = monotonic()

    @property
    def elapsed(self) -> float:
        return monotonic() - self._started

    @property
    def remaining(self) -> float:
        return self.timeout - self.elapsed


def _modeling_timeout(deadline: _Deadline, description: str) -> ZooMCPTimeoutError:
    return ZooMCPTimeoutError(
        f"The modeling engine did not complete {description} within "
        f"{deadline.timeout:g}s (waited {deadline.elapsed:.1f}s). The modeling "
        "session was closed; start a new one and retry, and simplify or shrink "
        "the input if it fails again."
    )


async def _recv_modeling_raw_frame(
    ws: ClientConnection,
    deadline: _Deadline,
    description: str,
) -> tuple[str | bytes, object]:
    """Read one frame, bounded by what is left of the whole call's budget.

    A live session interleaves unsolicited frames every few seconds. Applying
    the remaining whole-call budget to each read makes those frames consume it
    instead of restarting a fixed per-read timeout.
    """
    remaining = deadline.remaining
    if remaining <= 0:
        raise _modeling_timeout(deadline, description)

    try:
        raw_response = await asyncio.wait_for(ws.recv(), timeout=remaining)
    except TimeoutError as error:
        raise _modeling_timeout(deadline, description) from error
    try:
        response = json.loads(raw_response)
    except (TypeError, ValueError):
        response = None
    else:
        _observe_modeling_frame(response)
    return raw_response, response


async def _recv_modeling_frame(
    ws: ClientConnection,
    deadline: _Deadline,
    description: str,
    command_ids: Collection[UUID],
) -> SuccessWebSocketResponse:
    # Filter raw JSON frames before the SDK parses request_id into a UUID.
    request_ids = tuple(str(command_id) for command_id in command_ids)
    while True:
        raw_response, response = await _recv_modeling_raw_frame(
            ws, deadline, description
        )
        if isinstance(response, dict):
            if _skip_unrelated_modeling_failure(response, request_ids):
                continue
            if (
                response.get("success") is True
                and response.get("request_id") not in request_ids
            ):
                continue

        message = WebSocketResponse.model_validate_json(raw_response).root
        if not isinstance(message, SuccessWebSocketResponse):
            raise ZooMCPException("Received an unexpected websocket response")
        return message


async def _send_modeling_frame(
    ws: ClientConnection,
    payload: str | bytes,
    deadline: _Deadline,
    description: str,
) -> None:
    """Send one frame within the same wall-clock budget as its response."""
    remaining = deadline.remaining
    if remaining <= 0:
        raise _modeling_timeout(deadline, description)

    try:
        await asyncio.wait_for(ws.send(payload), timeout=remaining)
    except TimeoutError as error:
        raise _modeling_timeout(deadline, description) from error


def _skip_unrelated_modeling_failure(
    response: dict[str, object], request_ids: Collection[str]
) -> bool:
    """Raise matching command or session errors before the SDK validates error codes."""
    if response.get("success") is not False:
        return False
    request_id = response.get("request_id")
    if request_id is not None and request_id not in request_ids:
        return True

    errors = response.get("errors")
    details = []
    if isinstance(errors, list):
        for error in errors:
            if isinstance(error, dict) and isinstance(
                message := error.get("message"), str
            ):
                code = error.get("error_code", "error")
                details.append(f"{code}: {message}")
    message = "; ".join(details) if details else "No error message was provided"
    raise ZooMCPException(f"The modeling engine reported a failure: {message}")


async def _await_modeling_response(
    ws: ClientConnection,
    command_id: UUID,
    expected_response: type[_ModelingResponseT],
    response_description: str,
    deadline: _Deadline,
) -> _ModelingResponseT:
    """Read until the typed response for ``command_id`` arrives or time runs out."""
    message = await _recv_modeling_frame(
        ws, deadline, response_description, (command_id,)
    )
    response = message.resp.root
    if not isinstance(response, OptionModeling):
        raise ZooMCPException("Received an unexpected websocket response")
    modeling_response = response.data.modeling_response.root

    if not isinstance(modeling_response, expected_response):
        raise ZooMCPException(f"Received an unexpected {response_description} response")
    return modeling_response


async def _send_modeling_command(
    ws: ClientConnection,
    command: ModelingCmd,
    expected_response: type[_ModelingResponseT],
    response_description: str,
    deadline: _Deadline | None = None,
) -> _ModelingResponseT:
    """Send one modeling command and return its matching typed response.

    Without a ``deadline`` the command gets a budget of its own; callers that
    send several commands pass one in so the whole sequence is bounded.
    """
    if deadline is None:
        deadline = _Deadline()
    command_id = uuid4()
    await _send_modeling_frame(
        ws,
        WebSocketRequest(
            OptionModelingCmdReq(
                cmd=command,
                cmd_id=command_id,
            )
        ).model_dump_json(exclude_none=True),
        deadline,
        response_description,
    )

    return await _await_modeling_response(
        ws,
        command_id,
        expected_response,
        response_description,
        deadline,
    )


@api_operation
async def zoo_execute_modeling_command(
    command: ModelingCmd,
    expected_response: type[_ModelingResponseT],
    response_description: str,
    session_id: str,
) -> _ModelingResponseT:
    """Run one modeling command in an existing session."""
    async with _modeling_websocket(session_id) as ws:
        deadline = _Deadline()
        if isinstance(
            command.root,
            (
                OptionDefaultCameraCenterToSelection,
                OptionHighlightSetEntities,
                OptionSelectReplace,
                OptionSetSelectionFilter,
            ),
        ):
            await _ensure_modeling_graphics(ws, deadline)
        return await _send_modeling_command(
            ws,
            command,
            expected_response,
            response_description,
            deadline,
        )


async def _toggle_modeling_graphics(
    ws: ClientConnection, enabled: bool, deadline: _Deadline
) -> None:
    """Enable or disable CPU rendering through the typed modeling transport."""
    await _send_modeling_command(
        ws,
        ModelingCmd(OptionToggleGraphics(graphics_enabled=enabled)),
        ResponseToggleGraphics,
        "enable graphics" if enabled else "disable graphics",
        deadline,
    )


async def _ensure_modeling_graphics(ws: ClientConnection, deadline: _Deadline) -> None:
    """Enable CPU rendering once, retaining camera and selection until session close.

    Disabling graphics resets visual state, so persistent sessions keep their
    renderer after the first visual tool. Geometry-only work never initializes it.
    The session lock held by _modeling_websocket serializes this transition.
    """
    session = _active_modeling_session.get()
    if session is not None and session.graphics_enabled:
        return
    await _toggle_modeling_graphics(ws, True, deadline)
    if session is not None:
        session.graphics_enabled = True


@api_operation
async def zoo_snapshot(
    session_id: str,
    views: list[OptionDefaultCameraLookAt] | None = None,
    max_image_dimension: int = 512,
    padding: float = 0.1,
    zoom: bool = True,
    highlight_edges: bool = False,
) -> bytes:
    """Capture an existing modeling session as a JPEG, from one camera or several.

    The camera is always switched to an orthographic projection, since
    perspective distorts measurements read off the image. ``views`` gives the
    cameras to capture from; each is rendered in turn on the same connection
    and the results are tiled into one image. With no views, the scene is
    pointed isometrically when ``zoom`` is set, and otherwise captured from
    whatever camera it already has.

    Unless ``zoom`` is False each view is zoomed to fit first; a raw
    take_snapshot uses whatever camera the scene happens to have, which on a
    freshly executed project leaves the model a few pixels wide. Passing
    ``zoom=False`` is how a caller keeps framing it set up itself.

    Edge lines are hidden unless ``highlight_edges`` is True, so that entities
    highlighted via highlight_set_entities stand out instead of competing with
    the outline drawn on every edge in the scene. Order-independent transparency
    is enabled so material opacity is represented in the captured image.
    CPU graphics are initialized on the first visual tool and retained until the
    session is stopped, preserving camera framing, selections, and highlights.
    """
    # One budget for the whole capture. A per-command budget would multiply by
    # the command count, which for a first four-view capture is sixteen commands.
    deadline = _Deadline()

    async with _modeling_websocket(session_id) as ws:
        await _ensure_modeling_graphics(ws, deadline)
        await _send_modeling_command(
            ws,
            ModelingCmd(OptionDefaultCameraSetOrthographic()),
            ResponseDefaultCameraSetOrthographic,
            "orthographic camera",
            deadline,
        )

        # Scene-wide, so it is set once rather than per view.
        await _send_modeling_command(
            ws,
            ModelingCmd(OptionEdgeLinesVisible(hidden=not highlight_edges)),
            ResponseEdgeLinesVisible,
            "edge line visibility",
            deadline,
        )
        await _send_modeling_command(
            ws,
            ModelingCmd(OptionSetOrderIndependentTransparency(enabled=True)),
            ResponseSetOrderIndependentTransparency,
            "order-independent transparency",
            deadline,
        )

        zoom_to_fit = OptionZoomToFit(object_ids=[], padding=padding)

        jpeg_contents_list: list[bytes] = []
        for view in views or [None]:
            if view is not None:
                await _send_modeling_command(
                    ws,
                    ModelingCmd(view),
                    ResponseDefaultCameraLookAt,
                    "camera view",
                    deadline,
                )
            elif zoom:
                await _send_modeling_command(
                    ws,
                    ModelingCmd(OptionViewIsometric()),
                    ResponseViewIsometric,
                    "isometric view",
                    deadline,
                )

            if zoom:
                await _send_modeling_command(
                    ws,
                    ModelingCmd(zoom_to_fit),
                    ResponseZoomToFit,
                    "zoom to fit",
                    deadline,
                )

            response = await _send_modeling_command(
                ws,
                ModelingCmd(OptionTakeSnapshot(format=ImageFormat.JPEG)),
                ResponseTakeSnapshot,
                "snapshot",
                deadline,
            )
            jpeg_contents_list.append(response.data.contents)

    return await asyncio.to_thread(
        lambda: resize_image(
            create_image_collage(jpeg_contents_list),
            max_image_dimension,
        )
    )


@asynccontextmanager
async def _manufacturing_catalog_client() -> AsyncGenerator[AsyncKittyCAD, None]:
    """Provide an authenticated client and translate Factory catalog errors."""
    try:
        client = _new_zoo_client()
    except ValueError as exc:
        raise ZooMCPException(str(exc)) from exc

    try:
        async with client:
            yield client
    except KittyCADAPIError as exc:
        raise ZooMCPException(
            f"Could not load Zoo Factory catalog (HTTP {exc.status_code})."
        ) from exc
    except httpx.RequestError as exc:
        raise ZooMCPException("Could not reach Zoo Factory. Try again later.") from exc
    except ValueError as exc:
        raise ZooMCPException("Zoo Factory returned an invalid catalog.") from exc


@api_operation
async def zoo_list_manufacturing_materials() -> list[str]:
    """Return customer-visible Factory material names in catalog order."""
    async with _manufacturing_catalog_client() as client:
        materials = client.factory.get_user_factory_materials(limit=100)
        return [material.name async for material in materials]


@api_operation
async def zoo_list_manufacturing_finishes() -> list[str]:
    """Return customer-visible Factory finish names in catalog order."""
    async with _manufacturing_catalog_client() as client:
        finishes = client.factory.get_user_factory_finishes(limit=100)
        return [finish.name async for finish in finishes]


def _org_datasets_empty_or_raise(
    exc: KittyCADClientError,
) -> list[dict[str, str | None]]:
    """Treat a missing datasets endpoint as empty; re-raise anything else."""
    if exc.status_code == 404:
        return []
    raise ZooMCPException(f"Failed to list org datasets: {exc}") from exc


@api_operation
async def zoo_list_org_datasets(
    lookup_enabled: bool | None = True,
) -> list[dict[str, str | None]]:
    """List all datasets visible to the org tied to the current ZOO_API_TOKEN.

    Args:
        lookup_enabled: When True (the default), only datasets an org has left
            enabled for lookup are returned. Pass None to list every dataset
            regardless of its lookup setting, or False for only the excluded ones.

    Returns:
        A list of {"id": <uuid str>, "name": <str>, "description": <str | None>}
        entries, possibly empty.
    """
    logger.info("Listing org datasets (lookup_enabled=%s)", lookup_enabled)
    async with _new_zoo_client() as client:
        try:
            datasets = [
                dataset
                async for dataset in client.orgs.list_org_datasets(
                    limit=None, page_token=None, lookup_enabled=lookup_enabled
                )
            ]
        except KittyCADClientError as exc:
            return _org_datasets_empty_or_raise(exc)

    return [
        {"id": str(d.id), "name": d.name, "description": d.description}
        for d in datasets
    ]


@api_operation
async def zoo_list_org_skills() -> list[dict[str, str]]:
    """List all skills visible to the org tied to the current ZOO_API_TOKEN.

    Returns:
        A list of {"id": <uuid str>, "name": <str>, "description": <str>,
        "markdown": <str>} entries, possibly empty.
    """
    logger.info("Listing org skills")
    async with _new_zoo_client() as client:
        try:
            skills = [skill async for skill in client.orgs.list_org_skills(limit=100)]
        except KittyCADClientError as exc:
            raise ZooMCPException(f"Failed to list org skills: {exc}") from exc

    return [
        {
            "id": str(s.id),
            "name": s.name,
            "description": s.description,
            "markdown": s.markdown,
        }
        for s in skills
    ]


@api_operation
async def zoo_search_org_dataset_semantic(
    dataset_id: UUID,
    query: str,
    limit: int | None = None,
) -> list[dict]:
    """Semantic-search a dataset and return the top matching chunks.

    Args:
        dataset_id: UUID of the dataset (as returned by zoo_list_org_datasets).
        query: Natural-language query to embed and search with.
        limit: Optional max number of matches to return.

    Returns:
        A list of dicts with keys: source_file_path, content, similarity,
        chunk_index, conversion_id.
    """
    logger.info(
        "Semantic search in dataset %s for query of length %d", dataset_id, len(query)
    )
    async with _new_zoo_client() as client:
        try:
            matches = await client.orgs.search_org_dataset_semantic(
                id=dataset_id, q=query, limit=limit
            )
        except KittyCADClientError as exc:
            raise ZooMCPException(
                f"Failed to search dataset {dataset_id}: {exc}"
            ) from exc

    return [
        {
            "source_file_path": m.source_file_path,
            "content": m.content,
            "similarity": m.similarity,
            "chunk_index": m.chunk_index,
            "conversion_id": str(m.conversion_id),
        }
        for m in matches
    ]


# Four times the 64 MiB project capture limit in text-to-cad's dfm_execution.py.
MAX_PROJECT_BYTES = 256 * 1024 * 1024
_PROJECT_ATTEMPTS = 3
_PROJECT_TIMEOUT = 300.0
# Bound retained bytes per event loop; the entry limit also bounds empty files.
_PROJECT_CACHE_BYTES = MAX_PROJECT_BYTES
_PROJECT_CACHE_FILES = 1024
_project_file_caches: WeakKeyDictionary = WeakKeyDictionary()


class CreatedCloudProject(TypedDict):
    project_id: str
    title: str
    library_id: str | None
    entrypoint_path: str


@api_operation
async def zoo_create_cloud_project(
    title: str, library_id: str | None = None
) -> CreatedCloudProject:
    title = title.strip()
    if not title:
        raise ZooMCPException(
            "title must contain at least one non-whitespace character"
        )

    entrypoint_path = "main.kcl"
    body = CreateProjectRequest(title=title, entrypoint_path=entrypoint_path)
    if library_id is not None:
        try:
            body.library_id = UUID(library_id)
        except ValueError as exc:
            raise ZooMCPException("library_id must be a library UUID") from exc

    try:
        client = _new_zoo_client()
    except ValueError as exc:
        raise ZooMCPException(str(exc)) from exc

    check_before_retry = (
        "Check your Zoo cloud projects before retrying to avoid creating a duplicate."
    )
    try:
        async with asyncio.timeout(_PROJECT_TIMEOUT), client:
            project = await client.projects.create_project(
                body=body,
                file_attachments={entrypoint_path: b"// Add your model here.\n"},
            )
    except KittyCADAPIError as exc:
        message = f"Project API request failed with {exc}"
        if exc.status_code >= 500:
            message += f". {check_before_retry}"
        raise ZooMCPException(message) from exc
    except (httpx.RequestError, TimeoutError) as exc:
        raise ZooMCPException(
            f"Project creation request failed ({type(exc).__name__}). {check_before_retry}"
        ) from exc
    except (json.JSONDecodeError, UnicodeDecodeError, ValidationError) as exc:
        raise ZooMCPException(
            f"Project creation returned an unreadable response. {check_before_retry}"
        ) from exc

    if project is None:
        raise ZooMCPException(
            f"Project creation returned an empty response. {check_before_retry}"
        )
    return {
        "project_id": f"cloud:{project.id}",
        "title": project.title,
        "library_id": str(project.library_id)
        if project.library_id is not None
        else None,
        "entrypoint_path": project.entrypoint_path,
    }


def _project_path(path: str) -> str:
    """Canonical project-relative POSIX paths, never local filesystem paths."""
    if any(ord(char) < 32 or ord(char) == 127 for char in path):
        raise ZooMCPException("Project paths cannot contain control characters")
    # Match the API's normalization before checking relative path components.
    path = path.strip().replace("\\", "/")
    if path in ("", ".", "/"):
        return ""
    if path.startswith("/") or ".." in path.split("/"):
        raise ZooMCPException("Expected a project-relative POSIX path without '..'")
    result = str(PurePosixPath(path))
    return "" if result == "." else result


def _project_kind(files: dict, path: str) -> str | None:
    if not path:
        return "directory"
    if path in files:
        return "file"
    if any(name.startswith(path + "/") for name in files):
        return "directory"
    return None


def _project_subtree(files: dict[str, bytes], path: str) -> dict[str, bytes]:
    return {
        name: content
        for name, content in files.items()
        if name == path or name.startswith(path + "/")
    }


def _project_parent(files: dict, path: str) -> None:
    parent = str(PurePosixPath(path).parent)
    if _project_kind(files, "" if parent == "." else parent) != "directory":
        raise ZooMCPException(f"Parent directory does not exist: {parent}")


def _preserve_project_parent(files: dict[str, bytes], path: str) -> None:
    parent = str(PurePosixPath(path).parent)
    if (
        PurePosixPath(path).name != ".empty"
        and parent != "."
        and _project_kind(files, parent) is None
    ):
        # A zero-byte .empty file persists the directory in the file-only Project API.
        files[parent + "/.empty"] = b""


def _validate_project_paths(files: dict) -> None:
    for path in files:
        if not path or _project_path(path) != path:
            raise ZooMCPException("Project file paths must be canonical and nonempty")
        parent = PurePosixPath(path).parent
        while str(parent) != ".":
            if str(parent) in files:
                raise ZooMCPException("A project path is both a file and a directory")
            parent = parent.parent


def _check_project_size(total: int, limit: int) -> None:
    if total > limit:
        raise ZooMCPException(
            f"Project exceeds the {limit}-byte uncompressed size limit"
        )


@dataclass
class _ProjectSnapshot:
    metadata: dict
    files: dict[str, bytes]


_ProjectCacheKey: TypeAlias = tuple[str, bytes, str, int]


@dataclass
class _ProjectFileCache:
    files: OrderedDict[_ProjectCacheKey, bytes] = field(default_factory=OrderedDict)
    byte_size: int = 0

    def get(self, key: _ProjectCacheKey) -> bytes | None:
        content = self.files.get(key)
        if content is not None:
            self.files.move_to_end(key)
        return content

    def put(self, key: _ProjectCacheKey, content: bytes) -> None:
        if len(content) > _PROJECT_CACHE_BYTES:
            return
        previous = self.files.pop(key, None)
        if previous is not None:
            self.byte_size -= len(previous)
        self.files[key] = content
        self.byte_size += len(content)
        while (
            self.byte_size > _PROJECT_CACHE_BYTES
            or len(self.files) > _PROJECT_CACHE_FILES
        ):
            _, removed = self.files.popitem(last=False)
            self.byte_size -= len(removed)


def project_file_contents(contents: bytes | str) -> dict[str, str]:
    if isinstance(contents, str):
        return {"contents": contents, "encoding": "utf-8"}
    return {
        "contents": base64.b64encode(contents).decode("ascii"),
        "encoding": "base64",
    }


class ProjectFileSystem:
    """Authenticated filesystem operations on one existing cloud project.

    All mutations use the same complete-snapshot replacement pipeline. A bounded
    in-memory cache reuses verified file bytes; metadata is always fetched afresh.
    Instances capture client configuration when constructed.
    """

    def __init__(
        self,
        project_id: str,
        max_project_bytes: int = MAX_PROJECT_BYTES,
        *,
        expected_revision: str | None = None,
    ):
        if not project_id.startswith("cloud:"):
            raise ZooMCPException("project_id must have the cloud: prefix")
        try:
            self.id = UUID(project_id.removeprefix("cloud:"))
        except ValueError as exc:
            raise ZooMCPException(
                "project_id must contain a cloud project UUID"
            ) from exc
        if (
            not isinstance(max_project_bytes, int)
            or isinstance(max_project_bytes, bool)
            or max_project_bytes <= 0
        ):
            raise ZooMCPException("max_project_bytes must be positive")
        self.limit = max_project_bytes
        self.expected_revision = expected_revision
        try:
            self.config = get_client_config()
        except ValueError as exc:
            raise ZooMCPException(str(exc)) from exc
        self.url = f"{self.config.base_url.rstrip('/')}/user/projects/{self.id}"

    def _client(self) -> AsyncKittyCAD:
        client = AsyncKittyCAD(
            token=self.config.token,
            base_url=self.config.base_url.rstrip("/"),
            headers=dict(self.config.headers or {}),
            verify_ssl=ctx,
            timeout=60.0,
        )
        client.get_http_client().event_hooks["response"].append(_capture_rest_response)
        return client

    def _file_cache(self) -> _ProjectFileCache:
        loop = asyncio.get_running_loop()
        cache = _project_file_caches.get(loop)
        if cache is None:
            cache = _ProjectFileCache()
            _project_file_caches[loop] = cache
        return cache

    def _cache_key(self, entry: dict) -> _ProjectCacheKey | None:
        # New versions assign new file IDs even when the contents are unchanged.
        checksum = entry.get("sha256")
        if not checksum:
            return None
        credentials = json.dumps(
            [self.config.token, sorted((self.config.headers or {}).items())]
        ).encode()
        return self.url, sha256(credentials).digest(), checksum, entry["byte_size"]

    def _cache_uploaded_files(self, project: dict, files: dict[str, bytes]) -> None:
        cache = self._file_cache()
        for entry in project["files"]:
            content = files.get(entry["relative_path"])
            key = self._cache_key(entry)
            # The server can rewrite project.toml. Never cache submitted bytes
            # unless their size and hash match the acknowledged stored file.
            if (
                key is not None
                and content is not None
                and len(content) == entry["byte_size"]
                and sha256(content).hexdigest() == entry["sha256"]
            ):
                cache.put(key, content)

    @asynccontextmanager
    async def _operation(self) -> AsyncGenerator[AsyncKittyCAD, None]:
        deadline = asyncio.timeout(_PROJECT_TIMEOUT)
        try:
            async with deadline, self._client() as client:
                yield client
        except KittyCADAPIError as exc:
            raise ZooMCPException(f"Project API request failed with {exc}") from exc
        except httpx.RequestError as exc:
            raise ZooMCPException(
                f"Project API request failed ({type(exc).__name__}): {exc}. "
                "Check your connection and try again."
            ) from exc
        except TimeoutError as exc:
            if not deadline.expired():
                raise
            raise ZooMCPTimeoutError(
                "Project operation deadline exceeded; an upload may have completed. "
                "Inspect the latest project before retrying a mutation."
            ) from exc

    async def _metadata(self, client: AsyncKittyCAD) -> dict:
        project = await client.projects.get_project(id=self.id)
        data = project.model_dump(mode="json", exclude_unset=True)
        if not isinstance(data, dict) or not isinstance(data.get("revision"), str):
            raise ZooMCPException("Project response is missing its revision")
        entries = data.get("files")
        if not isinstance(entries, list):
            raise ZooMCPException("Project response is missing its file metadata")
        paths: dict[str, dict] = {}
        total = 0
        for entry in entries:
            path = _project_path(entry["relative_path"])
            if path != entry["relative_path"]:
                raise ZooMCPException("Project file paths must be canonical")
            size = entry["byte_size"]
            if not path or path in paths or not isinstance(size, int) or size < 0:
                raise ZooMCPException("Invalid project file metadata")
            paths[path] = entry
            total += size
        _check_project_size(total, self.limit)
        _validate_project_paths(paths)
        return data

    async def _download_file(
        self, client: AsyncKittyCAD, revision: str, entry: dict
    ) -> bytes:
        """Fetch exact bytes from one immutable version, bounded by its manifest."""
        cache = self._file_cache()
        key = self._cache_key(entry)
        if key is not None:
            cached = cache.get(key)
            if cached is not None:
                return cached
        try:
            version_id = UUID(revision)
        except ValueError as exc:
            raise ZooMCPException(
                "Project response has an invalid revision UUID"
            ) from exc
        file_id = UUID(entry["id"])
        size = entry["byte_size"]
        content = io.BytesIO()
        # Allow ZIP headers, long filenames, and DEFLATE overhead while bounding
        # the download independently of the size declared inside the archive.
        archive_limit = size + size // 1000 + 128 * 1024
        async with client.projects.download_project_version(
            id=self.id,
            version_id=version_id,
            format=ProjectArchiveFormat.ZIP,
            file_ids=[file_id],
        ) as response:
            async for chunk in response.aiter_bytes():
                if content.tell() + len(chunk) > archive_limit:
                    raise ZooMCPException("Project file archive exceeds its size limit")
                content.write(chunk)
        content.seek(0)
        try:
            with zipfile.ZipFile(content) as archive:
                members = archive.infolist()
                if len(members) != 1:
                    raise ZooMCPException(
                        "Project archive must contain only the requested file"
                    )
                member = members[0]
                if (
                    member.orig_filename != entry["relative_path"]
                    or member.is_dir()
                    or stat.S_ISLNK(member.external_attr >> 16)
                ):
                    raise ZooMCPException(
                        "Project archive does not contain the requested file"
                    )
                if member.file_size != size:
                    raise ZooMCPException(
                        "Project file does not match its declared byte size"
                    )
                with archive.open(member) as source:
                    data = source.read(size + 1)
        except (
            zipfile.BadZipFile,
            RuntimeError,
            NotImplementedError,
            zlib.error,
        ) as exc:
            raise ZooMCPException(f"Invalid project file archive: {exc}") from exc
        if len(data) != size:
            raise ZooMCPException("Project file does not match its declared byte size")
        if (
            entry.get("sha256") is not None
            and sha256(data).hexdigest() != entry["sha256"]
        ):
            raise ZooMCPException("Project file does not match its declared hash")
        if key is not None:
            cache.put(key, data)
        return data

    @staticmethod
    def kcl_entrypoint(metadata: dict) -> str | None:
        """Return the declared KCL file from a validated project manifest.

        Readers can inspect unsupported projects without enabling mutations.
        Match the exact canonical path that the Projects API will receive.
        """
        entrypoint = metadata.get("entrypoint_path")
        if (
            not isinstance(entrypoint, str)
            or PurePosixPath(entrypoint).suffix != ".kcl"
        ):
            return None
        if any(entry["relative_path"] == entrypoint for entry in metadata["files"]):
            return entrypoint
        return None

    async def _snapshot(self, client: AsyncKittyCAD) -> _ProjectSnapshot:
        """Fetch current metadata and reuse verified bytes for unchanged files."""
        metadata = await self._metadata(client)
        if (
            self.expected_revision is not None
            and metadata["revision"] != self.expected_revision
        ):
            raise ZooMCPException(
                "Project changed since it was read; inspect the latest contents and reconcile your edit before saving again."
            )
        if not metadata["access"]["can_edit"]:
            raise ZooMCPException("The caller cannot edit this project")
        if self.kcl_entrypoint(metadata) is None:
            raise ZooMCPException(
                "Filesystem mutations require an existing KCL entrypoint in the project"
            )
        files = {}
        for entry in metadata["files"]:
            files[entry["relative_path"]] = await self._download_file(
                client, metadata["revision"], entry
            )
        return _ProjectSnapshot(metadata, files)

    @api_operation
    async def access(self, path: str = ".") -> dict:
        path = _project_path(path)
        async with self._operation() as client:
            metadata = await self._metadata(client)
        self._stat(self._entries(metadata), path)
        return {"access": metadata["access"]}

    @api_operation
    async def stat(self, path: str = ".") -> dict:
        path = _project_path(path)
        async with self._operation() as client:
            metadata = await self._metadata(client)
        return {
            **self._stat(self._entries(metadata), path),
            "revision": metadata["revision"],
        }

    @staticmethod
    def _entries(metadata: dict) -> dict[str, dict]:
        """Index file and inferred directory metadata once per response."""

        def directory(path: str) -> dict:
            # Directories have no independent API record.
            return {
                "relative_path": path,
                "kind": "directory",
                "id": None,
                "created_at": None,
                "updated_at": None,
                "sha256": None,
                "byte_size": None,
                "content_type": None,
            }

        entries = {"": directory("")}
        for entry in metadata["files"]:
            path = entry["relative_path"]
            entries[path] = {**entry, "kind": "file"}
            for parent in PurePosixPath(path).parents:
                parent_path = "" if str(parent) == "." else str(parent)
                if parent_path in entries:
                    break
                entries[parent_path] = directory(parent_path)
        return entries

    @staticmethod
    def _stat(entries: dict[str, dict], path: str) -> dict:
        if path not in entries:
            raise ZooMCPException(f"Path does not exist: {path}")
        return entries[path]

    @api_operation
    async def readdir(self, path: str = ".") -> dict:
        path = _project_path(path)
        async with self._operation() as client:
            metadata = await self._metadata(client)
        entries = self._entries(metadata)
        if self._stat(entries, path)["kind"] != "directory":
            raise ZooMCPException(f"Not a directory: {path}")
        children = (
            name for name in entries if name and name.rpartition("/")[0] == path
        )
        return {
            "files": [entries[name] for name in sorted(children)],
            "revision": metadata["revision"],
        }

    @api_operation
    async def read_file(
        self, path: str, encoding: Literal["utf-8"] | None = None
    ) -> tuple[bytes | str, str]:
        """Return file contents paired with the content revision used to read them."""
        path = _project_path(path)
        if encoding not in (None, "utf-8"):
            raise ZooMCPException("Only utf-8 text decoding is supported")
        async with self._operation() as client:
            metadata = await self._metadata(client)
            for entry in metadata["files"]:
                if entry["relative_path"] == path:
                    content = await self._download_file(
                        client, metadata["revision"], entry
                    )
                    if encoding:
                        try:
                            return content.decode("utf-8"), metadata["revision"]
                        except UnicodeDecodeError as exc:
                            raise ZooMCPException(
                                f"File {path} is not valid UTF-8; use base64 encoding "
                                "to read binary files."
                            ) from exc
                    return content, metadata["revision"]
        raise ZooMCPException(f"Not a file: {path}")

    async def _put(
        self,
        client: AsyncKittyCAD,
        before: _ProjectSnapshot,
        files: dict[str, bytes],
        written_paths: set[str],
    ) -> dict:
        """Build and send one complete project replacement."""
        # The Projects API currently replaces the whole file set on save. Reuse
        # cached bytes to avoid downloading unchanged files, then upload the full
        # replacement until the API supports partial updates.
        metadata = before.metadata
        removed = before.files.keys() - files.keys()
        previews = {
            entry["relative_path"]
            for entry in metadata["files"]
            if entry["file_role"] == "preview_image"
        }
        # Omit carried-over previews so source edits get a fresh render. Preserve
        # explicitly written or copied previews even when their bytes are identical:
        # otherwise a successful write would omit the very file the caller wrote.
        files = {
            path: content
            for path, content in files.items()
            if path not in previews or path in written_paths
        }
        # Omit publication_status to preserve server-owned workflow states.
        body = UpdateProjectRequest(
            title=metadata["title"],
            description=metadata["description"],
            entrypoint_path=metadata["entrypoint_path"],
            category_ids=[UUID(value) for value in metadata["category_ids"]],
            expected_revision=metadata["revision"],
            deleted_paths=sorted(removed - previews),
        )
        try:
            project = await client.projects.update_project(
                id=self.id, body=body, file_attachments=dict(files)
            )
        except (json.JSONDecodeError, UnicodeDecodeError, ValidationError) as exc:
            raise ZooMCPException(
                "Project upload returned an unreadable response. Inspect the latest "
                "project revision before retrying a mutation."
            ) from exc
        except KittyCADAPIError as exc:
            if exc.status_code < 500:
                raise
            raise ZooMCPException(
                f"Project API upload failed with {exc}; "
                "an upload may have completed. Inspect the latest project "
                "before retrying a mutation."
            ) from exc
        except httpx.RequestError as exc:
            raise ZooMCPException(
                f"Project API upload failed ({type(exc).__name__}): {exc}; "
                "an upload may have completed. Inspect the latest project "
                "before retrying a mutation."
            ) from exc
        if project is None:
            raise ZooMCPException(
                "Project upload returned an empty response. Inspect the latest "
                "project revision before retrying a mutation."
            )
        return project.model_dump(mode="json", exclude_unset=True)

    async def _mutate(
        self,
        transform: Callable[[dict[str, bytes]], set[str]],
        *,
        allow_entrypoint_write: bool = False,
    ) -> dict:
        async with self._operation() as client:
            for _ in range(_PROJECT_ATTEMPTS):
                snapshot = await self._snapshot(client)
                # Reapply the requested operation to every refreshed snapshot.
                updated = snapshot.files.copy()
                written_paths = transform(updated)
                _validate_project_paths(updated)
                _check_project_size(sum(map(len, updated.values())), self.limit)
                # Check the final paths after directory moves and destination
                # resolution, using the current entrypoint on every retry.
                entrypoint = snapshot.metadata["entrypoint_path"]
                if entrypoint not in updated:
                    raise ZooMCPException(
                        f"Cannot remove or move the project entrypoint {entrypoint}"
                    )
                if entrypoint in written_paths and not allow_entrypoint_write:
                    raise ZooMCPException(
                        f"Cannot overwrite the project entrypoint {entrypoint} through copy or move"
                    )
                if snapshot.metadata["project_toml_path"] not in updated:
                    raise ZooMCPException(
                        "Cannot remove or move project.toml; the Project API requires "
                        "it and regenerates it when omitted"
                    )
                try:
                    project = await self._put(client, snapshot, updated, written_paths)
                except KittyCADClientError as exc:
                    # Only a 409 explicitly rejects the write and permits a fresh attempt.
                    if exc.status_code == 409:
                        if self.expected_revision is not None:
                            raise ZooMCPException(
                                "Project changed while saving; inspect the latest contents and reconcile your edit before saving again."
                            ) from exc
                        continue
                    raise
                self._cache_uploaded_files(project, updated)
                return project
            raise ZooMCPException(
                "Project write conflicted after three attempts; refresh and try again"
            )

    @api_operation
    async def write_file(self, path: str, contents: bytes | str) -> dict:
        path = _project_path(path)
        content = contents.encode("utf-8") if isinstance(contents, str) else contents

        def transform(files: dict[str, bytes]) -> set[str]:
            if _project_kind(files, path) == "directory":
                raise ZooMCPException(f"Cannot overwrite a directory: {path}")
            _project_parent(files, path)
            files[path] = content
            return {path}

        project = await self._mutate(transform, allow_entrypoint_write=True)
        if path == project["project_toml_path"]:
            # The API stamps cloud identity into the manifest. Use the acknowledged
            # version, even if another writer has since replaced the current one.
            entry = next(
                item for item in project["files"] if item["relative_path"] == path
            )
            try:
                async with self._operation() as client:
                    stored = await self._download_file(
                        client, project["revision"], entry
                    )
            except ZooMCPException as exc:
                raise ZooMCPException(
                    f"Project upload succeeded at revision {project['revision']}, "
                    f"but its stored manifest could not be read: {exc}"
                ) from exc
            contents = stored.decode("utf-8") if isinstance(contents, str) else stored
        return {
            **project,
            "path": path,
            **project_file_contents(contents),
        }

    @api_operation
    async def mkdir(self, path: str) -> dict:
        path = _project_path(path)

        def transform(files: dict[str, bytes]) -> set[str]:
            if _project_kind(files, path) is not None:
                raise ZooMCPException(f"Path already exists: {path}")
            _project_parent(files, path)
            files[path + "/.empty"] = b""
            return {path + "/.empty"}

        return await self._mutate(transform)

    @api_operation
    async def rm(self, path: str) -> dict:
        path = _project_path(path)
        if not path:
            raise ZooMCPException("Cannot remove the project root")

        def transform(files: dict[str, bytes]) -> set[str]:
            targets = _project_subtree(files, path)
            if not targets:
                raise ZooMCPException(f"Path does not exist: {path}")
            for name in targets:
                del files[name]
            _preserve_project_parent(files, path)
            return set()

        return await self._mutate(transform)

    async def _copy(self, source: str, destination: str, *, move: bool) -> dict:
        source, destination = _project_path(source), _project_path(destination)
        if not source:
            raise ZooMCPException("Cannot copy or move the project root")

        def transform(files: dict[str, bytes]) -> set[str]:
            kind = _project_kind(files, source)
            if kind is None:
                raise ZooMCPException(f"Path does not exist: {source}")
            target = destination
            if _project_kind(files, target) == "directory":
                target = str(PurePosixPath(target) / PurePosixPath(source).name)
            if source == target or (
                kind == "directory" and target.startswith(source + "/")
            ):
                raise ZooMCPException("Cannot copy or move a path into itself")
            _project_parent(files, target)
            target_kind = _project_kind(files, target)
            if target_kind and (kind == "directory" or target_kind == "directory"):
                raise ZooMCPException(
                    "Destination already exists or has an incompatible type"
                )
            selected = _project_subtree(files, source)
            written = {
                target + name[len(source) :]: content
                for name, content in selected.items()
            }
            files.update(written)
            if move:
                for name in selected:
                    del files[name]
                _preserve_project_parent(files, source)
            return set(written)

        return await self._mutate(transform)

    @api_operation
    async def cp(self, source: str, destination: str) -> dict:
        return await self._copy(source, destination, move=False)

    @api_operation
    async def mv(self, source: str, destination: str) -> dict:
        return await self._copy(source, destination, move=True)
