import argparse
import asyncio
import atexit
import base64
import binascii
import json
import math
import os
import shutil
import signal
import sys
import tempfile
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from types import FrameType
from typing import Annotated, Literal, TypeAlias, TypedDict, TypeVar
from uuid import UUID

import kcl
from kittycad.models import (
    CameraMovement,
    CurveGetEndPoints,
    CurveGetType,
    DefaultCameraCenterToSelection,
    DistanceType,
    EdgeGetLength,
    EngineUtilEvaluatePath,
    EntityGetAllChildUuids,
    EntityGetDistance,
    EntityGetIndex,
    EntityGetParentId,
    EntityGetSketchPaths,
    EntityType,
    GlobalAxis,
    HighlightSetEntities,
    ModelingCmd,
    SelectReplace,
    SetSelectionFilter,
)
from kittycad.models.distance_type import OptionEuclidean, OptionOnAxis
from kittycad.models.modeling_cmd import (
    OptionCurveGetEndPoints,
    OptionCurveGetType,
    OptionDefaultCameraCenterToSelection,
    OptionDefaultCameraLookAt,
    OptionEdgeGetLength,
    OptionEngineUtilEvaluatePath,
    OptionEntityGetAllChildUuids,
    OptionEntityGetDistance,
    OptionEntityGetIndex,
    OptionEntityGetParentId,
    OptionEntityGetSketchPaths,
    OptionHighlightSetEntities,
    OptionSelectReplace,
    OptionSetSelectionFilter,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionCurveGetEndPoints as ResponseCurveGetEndPoints,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionCurveGetType as ResponseCurveGetType,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionDefaultCameraCenterToSelection as ResponseDefaultCameraCenterToSelection,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionEdgeGetLength as ResponseEdgeGetLength,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionEngineUtilEvaluatePath as ResponseEngineUtilEvaluatePath,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionEntityGetAllChildUuids as ResponseEntityGetAllChildUuids,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionEntityGetDistance as ResponseEntityGetDistance,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionEntityGetIndex as ResponseEntityGetIndex,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionEntityGetParentId as ResponseEntityGetParentId,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionEntityGetSketchPaths as ResponseEntityGetSketchPaths,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionHighlightSetEntities as ResponseHighlightSetEntities,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionSelectReplace as ResponseSelectReplace,
)
from kittycad.models.ok_modeling_cmd_response import (
    OptionSetSelectionFilter as ResponseSetSelectionFilter,
)
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, ImageContent, TextContent, Tool, ToolAnnotations
from pydantic import ConfigDict, Field, FiniteFloat, TypeAdapter, with_config

from zoo_mcp import ZooMCPException, cloud_libraries, logger
from zoo_mcp.auth import LoginError, auth_command, start_saved_login
from zoo_mcp.client_config import get_client_config
from zoo_mcp.execution_jobs import (
    ArtifactImage,
    ExecutionError,
    ExecutionJob,
    ExecutionSubmission,
    UploadedInput,
    can_read_artifact_inline,
    execution_client,
    read_artifact_content,
)
from zoo_mcp.execution_tools import (
    cancel_job_execution,
    get_job_execution,
    list_job_executions,
    read_job_execution_logs,
)
from zoo_mcp.kcl_docs import (
    KCLDocs,
    get_doc_content,
    list_available_docs,
    lookup_docs,
)
from zoo_mcp.kcl_samples import (
    KCLSamples,
    SampleData,
    SamplePage,
    get_sample_content,
    list_available_samples,
    search_samples,
)
from zoo_mcp.manufacturing_docs import (
    ManufacturingDocs,
    catalog_topics,
    lookup_guidelines,
)
from zoo_mcp.utils.async_utils import run_blocking
from zoo_mcp.utils.image_utils import (
    encode_image,
    save_image_bytes_to_disk,
)
from zoo_mcp.zoo_tools import (
    MAX_PROJECT_BYTES,
    CameraView,
    CreatedCloudProject,
    FaceInfo,
    KclExportRequest,
    KclPhysicalPropertiesRequest,
    KclPhysicalProperty,
    KclSnapshotRequest,
    ProjectFileSystem,
    ResultZooExecuteKcl,
    _abort_all_modeling_sessions,
    project_file_contents,
    zoo_calculate_bounding_box_cad,
    zoo_calculate_cad_physical_properties,
    zoo_calculate_center_of_mass,
    zoo_calculate_mass,
    zoo_calculate_surface_area,
    zoo_calculate_volume,
    zoo_convert_cad_file,
    zoo_create_cloud_project,
    zoo_evaluate_kcl,
    zoo_execute_kcl,
    zoo_execute_modeling_command,
    zoo_face_info,
    zoo_format_kcl,
    zoo_get_modeling_sessions,
    zoo_get_sketch_constraint_status,
    zoo_import_cad_file,
    zoo_lint_and_fix_kcl,
    zoo_list_manufacturing_finishes,
    zoo_list_manufacturing_materials,
    zoo_list_org_datasets,
    zoo_list_org_skills,
    zoo_mock_execute_kcl,
    zoo_search_org_dataset_semantic,
    zoo_snapshot,
    zoo_start_modeling_session,
    zoo_stop_all_modeling_sessions,
    zoo_stop_modeling_session,
    zoo_visualize_sketch,
)

_PublicIndex = type[KCLDocs] | type[KCLSamples] | type[ManufacturingDocs]
_INDEX_LABELS: dict[_PublicIndex, str] = {
    KCLDocs: "KCL documentation",
    KCLSamples: "KCL samples",
    ManufacturingDocs: "Zoo manufacturing FAQ",
}
_index_tasks: dict[_PublicIndex, asyncio.Task[None]] = {}


def _get_index_task(index: _PublicIndex) -> asyncio.Task[None]:
    """Share an index's in-flight attempt and retry it after failure."""
    task = _index_tasks.get(index)
    if task is None or (task.done() and index._instance is None):
        task = asyncio.create_task(index.initialize(), name=index.__name__)

        def on_done(completed: asyncio.Task[None]) -> None:
            # Drop the task's request context without removing a newer retry.
            if _index_tasks.get(index) is completed:
                del _index_tasks[index]
            if completed.cancelled():
                return
            error = completed.exception()
            if error is not None:
                logger.warning(
                    "Failed to initialize %s index: %s", index.__name__, error
                )

        task.add_done_callback(on_done)
        _index_tasks[index] = task
    return task


async def _init_kcl_indexes() -> None:
    """Warm both indexes independently; tools observe their own fetch errors."""
    await asyncio.gather(
        _get_index_task(KCLDocs),
        _get_index_task(KCLSamples),
        return_exceptions=True,
    )


async def _ensure_index(index: _PublicIndex) -> None:
    """Await only the requested index, keeping shared work alive on cancellation."""
    if index._instance is not None:
        return
    await asyncio.shield(_get_index_task(index))
    if index._instance is None:
        raise ToolError(f"{_INDEX_LABELS[index]} index is unavailable; please retry")


@asynccontextmanager
async def _lifespan(_server: MCPServer) -> AsyncGenerator[None, None]:
    """Warm the KCL indexes at startup and release all public indexes on shutdown."""
    startup_task = asyncio.create_task(_init_kcl_indexes())
    login_task = start_saved_login()
    try:
        yield
    finally:
        tasks = [startup_task, *_index_tasks.values()]
        if login_task is not None:
            tasks.append(login_task)
        for task in tasks:
            if not task.done():
                task.cancel()
        try:
            await zoo_stop_all_modeling_sessions()
        finally:
            await asyncio.gather(*tasks, return_exceptions=True)
            _index_tasks.clear()
            for index in _INDEX_LABELS:
                index._instance = None
                index._init_lock = None


class _ZooMCPServer(MCPServer[None]):
    async def list_tools(self) -> list[Tool]:
        tools = await super().list_tools()
        for tool in tools:
            # Claude's directory reads annotations.title. Several tools share
            # the same behavior hints, so give each tool its own copy.
            if tool.title and tool.annotations:
                tool.annotations = tool.annotations.model_copy(
                    update={"title": tool.title}
                )

            if tool.name == "submit_job_execution":
                # Claude checks the parameter type without resolving $ref.
                # Pydantic omits the redundant type when generating the schema.
                tool.input_schema = deepcopy(tool.input_schema)
                tool.input_schema["properties"]["submission"]["type"] = "object"
        return tools


mcp = _ZooMCPServer(
    name="Zoo MCP Server",
    instructions=(
        "Zoo MCP provides tools for CAD modeling, KCL development, geometry "
        "analysis, file conversion, visualization, cloud project management, "
        "remote job execution, organization datasets and skills, and CNC "
        "manufacturing guidance.\n\n"
        "When the user chooses Zoo to create or edit a CAD model, build the "
        "geometry in KCL and provide the editable source. If unsure whether "
        "KCL supports a feature, check lookup_kcl_docs and try a small KCL "
        "example. Use evaluate_kcl to run the model and collect requested "
        "previews, measurements, and exports together. "
        "Pass snapshot_request={} for an isometric preview. Use snapshot "
        "to preview a model already in an open session. If Zoo cannot produce "
        "a requested output, keep the working KCL and explain the specific "
        "limitation before switching workflows.\n\n"
        "After reconnecting or an unknown session error, call "
        "get_modeling_sessions. Hosted sessions can expire while idle. "
        "If the list is empty, call start_modeling_session and reload the "
        "scene with execute_kcl or import_cad_file. Use entity IDs from "
        "the current scene.\n\n"
        "Zoo offers CNC machining services. Use get_manufacturing_guidelines "
        "for design limits. For current availability, call "
        "list_manufacturing_materials or list_manufacturing_finishes directly."
    ),
    log_level="INFO",
    lifespan=_lifespan,
)


# An annotation covers all modes, including optional file outputs and session edits.
_READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, open_world_hint=False
)
_PUBLIC_LOOKUP = ToolAnnotations(
    read_only_hint=True, destructive_hint=False, open_world_hint=True
)
_WRITE = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, open_world_hint=False
)
_DESTRUCTIVE_WRITE = ToolAnnotations(
    read_only_hint=False, destructive_hint=True, open_world_hint=False
)


_ModelingResponseT = TypeVar("_ModelingResponseT")


async def _modeling_command(
    command: ModelingCmd,
    expected_response: type[_ModelingResponseT],
    response_description: str,
    session_id: str,
) -> _ModelingResponseT:
    """Run a modeling command through the asynchronous websocket."""
    return await zoo_execute_modeling_command(
        command,
        expected_response,
        response_description,
        session_id,
    )


@mcp.tool(title="Upload a job input file", annotations=_WRITE)
async def upload_job_execution_input(input_file: str) -> UploadedInput:
    """Upload a file from the MCP server. Use the returned ID as an input to submit_job_execution."""
    path = Path(input_file)
    if not path.is_file():
        raise ExecutionError("The selected execution input is not a file.")
    async with execution_client() as client:
        return await client.upload(path)


@mcp.tool(title="Start a job", annotations=_WRITE)
async def submit_job_execution(
    submission: ExecutionSubmission,
    idempotency_key: Annotated[str, Field(min_length=1, max_length=128)],
) -> ExecutionJob:
    """Start a remote job with an argv command and workspace-relative inputs and outputs.
    If the response is lost, retry with the same key and uploaded IDs or list existing jobs.
    """
    async with execution_client() as client:
        return await client.submit(submission, idempotency_key)


mcp.add_tool(
    get_job_execution, title="Get job status and results", annotations=_READ_ONLY
)
mcp.add_tool(list_job_executions, title="List jobs", annotations=_READ_ONLY)
mcp.add_tool(read_job_execution_logs, title="Read job logs", annotations=_READ_ONLY)
mcp.add_tool(cancel_job_execution, title="Cancel a job", annotations=_DESTRUCTIVE_WRITE)


@mcp.tool(title="Read or download a job output", annotations=_WRITE)
async def use_job_execution_artifact(
    job_id: UUID,
    artifact_id: UUID,
    action: Literal["read", "download"] = "read",
    destination: str | None = None,
    offset: Annotated[int, Field(ge=0)] = 0,
) -> CallToolResult:
    """Read a retained output as paged UTF-8 text or an inline image. To save any format,
    use download with a new file path on the MCP server. Only text reads accept a byte offset.
    """
    if offset < 0 or (action != "read" and offset != 0):
        raise ExecutionError("offset is nonnegative and only supported for reads.")
    if action == "download" and not destination:
        raise ExecutionError("A download requires an explicit destination file.")
    if action == "read" and destination is not None:
        raise ExecutionError("destination is only supported for downloads.")
    target = Path(destination).absolute() if destination else None
    if target is not None and target.exists():
        raise ExecutionError("The download destination already exists.")
    async with execution_client() as client:
        artifact = await client.artifact(job_id, artifact_id)
        data = {"artifact": artifact.model_dump(mode="json"), "job_id": str(job_id)}
        image = None
        if action == "read" and not can_read_artifact_inline(artifact, offset):
            data["message"] = (
                "This image exceeds the host's inline size limit. "
                "Use action='download' with a destination to save it."
            )
        else:
            async with client.download(job_id, artifact) as path:
                if target is not None:
                    await run_blocking(_save_execution_artifact, path, target)
                    data["destination"] = str(target)
                else:
                    content = await run_blocking(
                        read_artifact_content, path, artifact.path, offset
                    )
                    if isinstance(content, ArtifactImage):
                        image = ImageContent(
                            type="image", mime_type=content.mime_type, data=content.data
                        )
                    else:
                        text, next_offset = content
                        data.update(text=text, next_offset=next_offset)
        result = CallToolResult(
            structured_content=data,
            content=[TextContent(type="text", text=json.dumps(data))],
        )
        if image is not None:
            result.content.append(image)
        return result


def _save_execution_artifact(source: Path, destination: Path) -> None:
    """Publish the closed, complete file exclusively on the destination filesystem."""
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / "artifact"
        with source.open("rb") as input_file, temporary.open("wb") as output:
            shutil.copyfileobj(input_file, output, length=65536)
        try:
            if sys.platform == "win32":
                # Windows rename is exclusive and also works on volumes without hard links.
                os.rename(temporary, destination)
            else:
                os.link(temporary, destination)
        except FileExistsError:
            raise ExecutionError("The download destination already exists.") from None


@mcp.tool(title="Calculate center of mass", annotations=_WRITE)
async def calculate_center_of_mass(input_file: str, unit_length: str) -> dict | str:
    """Calculate the center of mass of a 3d object represented by the input file.

    Uploads the file to Zoo for a center-of-mass calculation.

    Args:
        input_file (str): The path of the file to get the mass from. The file should be one of the supported formats: .fbx, .gltf, .iges, .igs, .obj, .ply, .sldprt, .step, .stp, .stl (case-insensitive)
        unit_length (str): The unit of length to return the result in. One of 'cm', 'ft', 'in', 'm', 'mm', 'yd'

    Returns:
        dict: The center of mass in the specified length unit.
    """

    logger.info("calculate_center_of_mass tool called for file: %s", input_file)

    try:
        com = await zoo_calculate_center_of_mass(
            file_path=input_file, unit_length=unit_length
        )
        return com
    except Exception as e:
        raise ToolError(
            f"There was an error calculating the center of mass of the file: {e}"
        ) from e


@mcp.tool(title="Calculate mass", annotations=_WRITE)
async def calculate_mass(
    input_file: str, unit_mass: str, unit_density: str, density: float
) -> float:
    """Calculate the mass of a 3d object represented by the input file.

    Uploads the file to Zoo for a mass calculation.

    Args:
        input_file (str): The path of the file to get the mass from. The file should be one of the supported formats: .fbx, .gltf, .iges, .igs, .obj, .ply, .sldprt, .step, .stp, .stl (case-insensitive)
        unit_mass (str): The unit of mass to return the result in. One of 'g', 'kg', 'lb'.
        unit_density (str): The unit of density to calculate the mass. One of 'lb:ft3', 'kg:m3'.
        density (float): The density of the material.

    Returns:
        float: The mass in the requested unit.
    """

    logger.info("calculate_mass tool called for file: %s", input_file)

    try:
        mass = await zoo_calculate_mass(
            file_path=input_file,
            unit_mass=unit_mass,
            unit_density=unit_density,
            density=density,
        )
        return mass
    except Exception as e:
        raise ToolError(
            f"There was an error calculating the mass of the file: {e}"
        ) from e


@mcp.tool(title="Calculate surface area", annotations=_WRITE)
async def calculate_surface_area(input_file: str, unit_area: str) -> float:
    """Calculate the surface area of a 3d object represented by the input file.

    Uploads the file to Zoo for a surface-area calculation.

    Args:
        input_file (str): The path of the file to get the surface area from. The file should be one of the supported formats: .fbx, .gltf, .iges, .igs, .obj, .ply, .sldprt, .step, .stp, .stl (case-insensitive)
        unit_area (str): The unit of area to return the result in. One of 'cm2', 'dm2', 'ft2', 'in2', 'km2', 'm2', 'mm2', 'yd2'.

    Returns:
        float: The surface area in the requested unit.
    """

    logger.info("calculate_surface_area tool called for file: %s", input_file)

    try:
        surface_area = await zoo_calculate_surface_area(
            file_path=input_file, unit_area=unit_area
        )
        return surface_area
    except Exception as e:
        raise ToolError(
            f"There was an error calculating the surface area of the file: {e}"
        ) from e


@mcp.tool(title="Calculate volume", annotations=_WRITE)
async def calculate_volume(input_file: str, unit_volume: str) -> float:
    """Calculate the volume of a 3d object represented by the input file.

    Uploads the file to Zoo for a volume calculation.

    Args:
        input_file (str): The path of the file to get the volume from. The file should be one of the supported formats: .fbx, .gltf, .iges, .igs, .obj, .ply, .sldprt, .step, .stp, .stl (case-insensitive)
        unit_volume (str): The unit of volume to return the result in. One of 'cm3', 'ft3', 'in3', 'm3', 'mm3', 'yd3', 'usfloz', 'usgal', 'l', 'ml'.

    Returns:
        float: The volume in the requested unit.
    """

    logger.info("calculate_volume tool called for file: %s", input_file)

    try:
        volume = await zoo_calculate_volume(file_path=input_file, unit_vol=unit_volume)
        return volume
    except Exception as e:
        raise ToolError(
            f"There was an error calculating the volume of the file: {e}"
        ) from e


@mcp.tool(title="Calculate CAD physical properties", annotations=_WRITE)
async def calculate_cad_physical_properties(
    input_file: str,
    unit_length: str,
    unit_mass: str,
    unit_density: str,
    density: float,
    unit_area: str,
    unit_volume: str,
) -> dict | str:
    """Calculate physical properties (volume, mass, surface area, center of mass, bounding box) of a CAD file.

    Uploads the file to Zoo for each requested calculation and, when needed,
    for conversion to STL to measure the bounding box.

    Args:
        input_file (str): The path of the file. The file should be one of the supported formats: .fbx, .gltf, .iges, .igs, .obj, .ply, .sldprt, .step, .stp, .stl (case-insensitive)
        unit_length (str): The unit of length for center of mass. One of 'cm', 'ft', 'in', 'm', 'mm', 'yd'.
        unit_mass (str): The unit of mass for the mass result. One of 'g', 'kg', 'lb'.
        unit_density (str): The unit of density for the material. One of 'lb:ft3', 'kg:m3'.
        density (float): The density of the material.
        unit_area (str): The unit of area for surface area. One of 'cm2', 'dm2', 'ft2', 'in2', 'km2', 'm2', 'mm2', 'yd2'.
        unit_volume (str): The unit of volume. One of 'cm3', 'ft3', 'in3', 'm3', 'mm3', 'yd3', 'usfloz', 'usgal', 'l', 'ml'.

    Returns:
        dict: The volume, mass, surface area, center of mass, and bounding box.
    """

    logger.info(
        "calculate_cad_physical_properties tool called for file: %s", input_file
    )

    try:
        return await zoo_calculate_cad_physical_properties(
            file_path=input_file,
            unit_length=unit_length,
            unit_mass=unit_mass,
            unit_density=unit_density,
            density=density,
            unit_area=unit_area,
            unit_vol=unit_volume,
        )
    except Exception as e:
        raise ToolError(
            f"There was an error calculating physical properties of the file: {e}"
        ) from e


@mcp.tool(title="Measure the CAD bounding box", annotations=_WRITE)
async def calculate_bounding_box_cad(
    input_file: str,
) -> dict | str:
    """Calculate the bounding box of a CAD file.

    Reads STL meshes directly. Other formats are uploaded to Zoo for conversion to STL.

    Args:
        input_file (str): The path of the CAD file. The file should be one of the supported formats: .fbx, .gltf, .iges, .igs, .obj, .ply, .sldprt, .step, .stp, .stl (case-insensitive)

    Returns:
        dict: The center and dimensions, each with x, y, and z coordinates.
    """

    logger.info("calculate_bounding_box_cad tool called for file: %s", input_file)

    try:
        return await zoo_calculate_bounding_box_cad(file_path=input_file)
    except Exception as e:
        raise ToolError(
            f"There was an error calculating the bounding box of the file: {e}"
        ) from e


@mcp.tool(title="Convert a CAD file", annotations=_DESTRUCTIVE_WRITE)
async def convert_cad_file(
    input_file: str,
    export_path: str | None = None,
    export_format: str | None = None,
) -> str:
    """Convert a CAD file to another format.

    Args:
        input_file: Path to a .fbx, .gltf, .iges, .igs, .obj, .ply, .sldprt,
            .step, .stp, or .stl file.
        export_path: Output filename or existing directory. A successful conversion
            overwrites a named file. Omit the path or supply a directory to create
            a temporary file.
        export_format: One of fbx, glb, gltf, iges, obj, ply, step, or stl.
            Defaults to the filename extension, or step for a temporary file.
            An explicit format must match the extension. Names are case-insensitive
            and the aliases .igs and .stp mean IGES and STEP.

    Returns:
        str: The path to the converted CAD file.
    """

    logger.info("convert_cad_file tool called")

    try:
        output_path = await zoo_convert_cad_file(
            input_file=input_file, export_path=export_path, export_format=export_format
        )
        return str(output_path)
    except Exception as e:
        raise ToolError(f"There was an error converting the CAD file: {e}") from e


class ExecuteKclOutput(TypedDict):
    result: ResultZooExecuteKcl


@mcp.tool(title="Execute KCL", annotations=_DESTRUCTIVE_WRITE)
async def execute_kcl(
    kcl_code: str | None = None,
    kcl_path: str | None = None,
    session_id: str | None = None,
) -> Annotated[CallToolResult, ExecuteKclOutput]:
    """Execute KCL code given a string of KCL code or a path to a KCL project. Either kcl_code or kcl_path must be provided. If kcl_path is provided, it should point to a .kcl file or a directory containing a main.kcl file.

    Prefer evaluate_kcl when execution, measurements, snapshots, or exports are
    needed together; it collects them from one execution.

    Executing kcl_code does not save a .kcl source file. For model creation,
    save the source and required project files with the client's authorized
    file-editing tools, then validate the saved project using kcl_path and
    include the editable KCL files in the handoff.

    Running in an existing session resets its scene, executes the project, and
    saves the artifact graph to a temporary JSON file. The tool returns that
    path. Use entity IDs from the new graph for subsequent queries. An
    operation ID such as an extrusion may have no corresponding scene entity.
    Local execution skips the artifact graph and can have large network
    overhead depending on the model.

    Args:
        kcl_code (str | None): Self-contained KCL code to execute. Standard-library imports are allowed; filesystem imports require kcl_path.
        kcl_path (str | None): The path to a KCL file to execute. The path should point to a .kcl file or a directory containing a main.kcl file. Dependencies and symlink targets must remain inside the entrypoint's directory.
        session_id: An open modeling session in which to execute the KCL.

    Returns:
        ResultZooExecuteKcl: Separate mock_preflight and real_execution outcomes,
                            each with status, message, and diagnostics. Mock errors
                            return immediately with real_execution not_run; mock
                            warnings remain visible and allow real execution.
                            Known mock-engine limitations are warnings.
                            Session successes include path_artifact_graph.
                            Transient local failures may retry real execution
                            without repeating preflight.
    """

    logger.info("execute_kcl tool called")

    result = await zoo_execute_kcl(
        kcl_code=kcl_code,
        kcl_path=kcl_path,
        session_id=session_id,
    )
    data = TypeAdapter(ResultZooExecuteKcl).dump_python(result, mode="json")
    return CallToolResult(
        structured_content={"result": data},
        content=[TextContent(type="text", text=json.dumps(data))],
        is_error=not result.ok,
    )


NamedCameraView: TypeAlias = Literal[
    "front",
    "back",
    "left",
    "right",
    "top",
    "bottom",
    "isometric",
    "isometric_front_right",
    "isometric_front_left",
    "isometric_back_right",
    "isometric_back_left",
]


@with_config(ConfigDict(extra="forbid"))
@dataclass(frozen=True)
class EvaluationCamera:
    """Custom camera with explicit position, target, and up direction."""

    up: Annotated[
        list[FiniteFloat],
        Field(
            min_length=3,
            max_length=3,
            description="Dimensionless up direction [x, y, z]; must be nonzero and not parallel to the viewing direction.",
        ),
    ]
    vantage: Annotated[
        list[FiniteFloat],
        Field(
            min_length=3,
            max_length=3,
            description="Camera position [x, y, z] in millimeters, regardless of the KCL model's units; must differ from center.",
        ),
    ]
    center: Annotated[
        list[FiniteFloat],
        Field(
            min_length=3,
            max_length=3,
            description="Look-at target [x, y, z] in millimeters, regardless of the KCL model's units.",
        ),
    ]

    def __post_init__(self) -> None:
        if any(
            len(vector) != 3 or not all(math.isfinite(n) for n in vector)
            for vector in (self.up, self.vantage, self.center)
        ):
            raise ValueError(
                "Camera up, vantage, and center require three finite numbers"
            )
        direction = [v - c for v, c in zip(self.vantage, self.center, strict=True)]
        cross = [
            direction[1] * self.up[2] - direction[2] * self.up[1],
            direction[2] * self.up[0] - direction[0] * self.up[2],
            direction[0] * self.up[1] - direction[1] * self.up[0],
        ]
        if not any(cross):
            raise ValueError("Camera direction and up must be nonzero and nonparallel")

    def to_native(self) -> kcl.CameraLookAt:
        return CameraView.to_kcl_camera(asdict(self))


@with_config(ConfigDict(extra="forbid"))
@dataclass(frozen=True)
class EvaluationSnapshotRequest:
    """Snapshot options. An empty object requests one isometric image."""

    views: Annotated[
        tuple[NamedCameraView | EvaluationCamera, ...],
        Field(
            min_length=1,
            max_length=4,
            description="One to four named views or custom camera objects, in output order.",
        ),
    ] = ("isometric",)
    padding: Annotated[
        float,
        Field(
            ge=0,
            allow_inf_nan=False,
            description="Nonnegative zoom-to-fit padding factor.",
        ),
    ] = 0.1
    zoom: Annotated[
        bool | None,
        Field(
            description="Zoom to fit. Omit or use null for automatic fitting of named views and explicit framing of custom cameras. Named views require true or null."
        ),
    ] = None
    highlight_edges: Annotated[
        bool, Field(description="Draw model edges in the rendered snapshots.")
    ] = False
    max_image_dimension: Annotated[
        int,
        Field(gt=0, description="Maximum width or height of each image, in pixels."),
    ] = 512

    def __post_init__(self) -> None:
        if not math.isfinite(self.padding) or self.padding < 0:
            raise ValueError("Snapshot padding must be finite and nonnegative")
        if self.zoom is False and any(isinstance(view, str) for view in self.views):
            raise ValueError("Named snapshot views require zoom-to-fit")

    def to_native(self) -> KclSnapshotRequest:
        return KclSnapshotRequest(
            tuple(
                view.to_native() if isinstance(view, EvaluationCamera) else view
                for view in self.views
            ),
            padding=self.padding,
            zoom=self.zoom,
            highlight_edges=self.highlight_edges,
            max_image_dimension=self.max_image_dimension,
        )


@with_config(ConfigDict(extra="forbid"))
@dataclass(frozen=True)
class EvaluationPhysicalPropertiesRequest:
    """Requested measurements and their output units. Mass also requires material density."""

    properties: Annotated[
        tuple[KclPhysicalProperty, ...],
        Field(
            min_length=1,
            description="Measurements to collect; only these properties are computed.",
        ),
    ]
    unit_length: Annotated[
        Literal["cm", "ft", "in", "m", "mm", "yd"],
        Field(description="Output unit for center_of_mass and bounding_box."),
    ] = "mm"
    unit_mass: Annotated[
        Literal["g", "kg", "lb"], Field(description="Output unit for mass.")
    ] = "g"
    unit_density: Annotated[
        Literal["lb:ft3", "kg:m3"] | None,
        Field(
            description="Unit of the supplied material density. Required together with density when properties includes mass."
        ),
    ] = None
    density: Annotated[
        FiniteFloat | None,
        Field(
            description="Material density in unit_density. Required together with unit_density when properties includes mass."
        ),
    ] = None
    unit_area: Annotated[
        Literal["cm2", "dm2", "ft2", "in2", "km2", "m2", "mm2", "yd2"],
        Field(description="Output unit for surface_area."),
    ] = "mm2"
    unit_volume: Annotated[
        Literal["cm3", "mm3", "ft3", "in3", "m3", "yd3", "usfloz", "usgal", "l", "ml"],
        Field(description="Output unit for volume."),
    ] = "mm3"

    def __post_init__(self) -> None:
        if "mass" in self.properties:
            if self.density is None:
                raise ValueError("density is required when requesting mass")
            if self.unit_density is None:
                raise ValueError("unit_density is required when requesting mass")

    def to_native(self) -> KclPhysicalPropertiesRequest:
        return KclPhysicalPropertiesRequest(**asdict(self))


@mcp.tool(title="Evaluate a KCL model", annotations=_WRITE)
async def evaluate_kcl(
    kcl_code: str | None = None,
    kcl_path: str | None = None,
    snapshot_request: Annotated[
        EvaluationSnapshotRequest | None,
        Field(
            description="Optional snapshots; omit to skip rendering, or pass {} for an isometric image.",
            examples=[
                {"views": ["front", "isometric"]},
                {
                    "views": [
                        {
                            "up": [0, 0, 1],
                            "vantage": [150, -150, 120],
                            "center": [0, 0, 0],
                        }
                    ]
                },
            ],
        ),
    ] = None,
    physical_properties_request: Annotated[
        EvaluationPhysicalPropertiesRequest | None,
        Field(
            description="Optional measurements and output units; omit to skip. Mass requires density and unit_density.",
            examples=[
                {
                    "properties": ["volume", "bounding_box"],
                    "unit_volume": "mm3",
                    "unit_length": "mm",
                },
                {
                    "properties": ["mass"],
                    "density": 1000,
                    "unit_density": "kg:m3",
                    "unit_mass": "g",
                },
            ],
        ),
    ] = None,
    exports: list[KclExportRequest] | None = None,
) -> CallToolResult:
    """Execute KCL once and collect requested measurements, snapshots and exports.

    Prefer this when several checks or final export formats are known in advance.
    Provide exactly one source: self-contained kcl_code or a saved kcl_path project.
    Save editable source separately; inline code does not create a source file.
    Mock errors prevent hosted execution. The isolated session closes after the
    operation; no persistent session ID is needed or returned.

    snapshot_request: Optional views (1–4 named views or camera dicts with up,
        vantage, center). An empty object requests one isometric image. Named
        views use zoom-to-fit; custom views default to their explicit framing.
    physical_properties_request: Optional properties list (volume, mass,
        surface_area, center_of_mass, bounding_box) and units. Mass additionally
        requires density and unit_density. Only requested properties are measured.
    exports: Optional format/destination_dir pairs. Each format needs a separate,
        non-overlapping directory, created if missing. Returned bundle filenames
        are preserved; existing files are not overwritten. Request final formats
        together rather than executing separately for each export. Use sldprt
        for a native SolidWorks part when enabled for your account or
        organization.

    Returns structured execution/inspection outcomes and per-export statuses and
    file paths, plus an inline image when requested and available. ok describes
    execution only. The tool reports an error if execution or any requested
    snapshot, measurement, or export fails.
    Output failures never rerun geometry; successful outputs remain available.
    """
    if (kcl_code is None) == (kcl_path is None):
        raise ToolError("Provide exactly one of kcl_code or kcl_path")
    result = await zoo_evaluate_kcl(
        kcl_code=kcl_code,
        kcl_path=kcl_path,
        snapshot_request=snapshot_request.to_native() if snapshot_request else None,
        physical_properties_request=(
            physical_properties_request.to_native()
            if physical_properties_request is not None
            else None
        ),
        exports=exports,
    )
    data = asdict(result)
    image_bytes = data["inspection"].pop("rendered_snapshot")
    output_failed = (
        result.inspection.rendered_snapshots_status in ("failed", "partial")
        or result.inspection.physical_analysis_status in ("failed", "partial")
        or any(export.status == "failed" for export in result.exports)
    )
    response = CallToolResult(
        structured_content=data,
        content=[TextContent(type="text", text=json.dumps(data))],
        is_error=not result.ok or output_failed,
    )
    if image_bytes is not None:
        response.content.append(encode_image(image_bytes))
    return response


@mcp.tool(title="Start a modeling session", annotations=_WRITE)
async def start_modeling_session() -> str:
    """Open an empty CPU modeling session for subsequent tools.

    Call get_modeling_sessions first, especially after reconnecting. Zoo's
    hosted service can retire the worker after 30 minutes of inactivity.
    Only one session can be open per worker. If a session is open or still
    connecting, the error identifies it. Reuse an existing session for the
    same scene or stop it before starting another.

    Pass the returned session_id to execute_kcl or import_cad_file to load
    the scene, then reuse it for snapshots and queries. Call
    stop_modeling_session when finished.

    Returns:
        str: The session ID to pass to session-aware modeling tools.
    """
    logger.info("start_modeling_session tool called")
    return await zoo_start_modeling_session()


@mcp.tool(title="List modeling sessions", annotations=_READ_ONLY)
async def get_modeling_sessions() -> list[str]:
    """List modeling sessions owned by the current MCP server process.

    Call after reconnecting or an unknown session error. Reuse the returned
    session_id if it holds the intended scene. A server restart, hosted worker
    idle expiry, or engine disconnect can discard the session.

    If the list is empty, call start_modeling_session, then execute_kcl or
    import_cad_file with the new session_id. Refresh entity IDs from the
    reloaded scene before retrying a query.

    Returns:
        list[str]: Active modeling session IDs, currently empty or one item.
    """
    logger.info("get_modeling_sessions tool called")
    return zoo_get_modeling_sessions()


@mcp.tool(title="Import CAD into a modeling session", annotations=_WRITE)
async def import_cad_file(session_id: str, input_file: str) -> str:
    """Import a CAD file into an existing modeling session.

    Args:
        session_id: The ID returned by start_modeling_session.
        input_file: Path to a .fbx, .gltf, .iges, .igs, .obj, .ply, .sldprt,
                    .step, .stp, or .stl file. IGES and STEP import as meshes.

    Returns:
        str: The modeling engine ID of the imported object.
    """
    logger.info("import_cad_file tool called for file: %s", input_file)
    return await zoo_import_cad_file(session_id=session_id, input_file=input_file)


@mcp.tool(title="Stop a modeling session", annotations=_DESTRUCTIVE_WRITE)
async def stop_modeling_session(session_id: str) -> None:
    """Close a persistent modeling websocket session.

    Also accepts the ID of a session that is still connecting, which cancels
    that start and frees the slot for a new start_modeling_session call.

    Args:
        session_id: The ID returned by start_modeling_session, or the one named
                    by a "already open or starting" error.

    Returns:
        None
    """
    logger.info("stop_modeling_session tool called")
    await zoo_stop_modeling_session(session_id)


@mcp.tool(title="Format KCL", annotations=_DESTRUCTIVE_WRITE)
async def format_kcl(
    kcl_code: str | None = None,
    kcl_path: str | None = None,
) -> str:
    """Format KCL code given a string of KCL code or a path to a KCL project. Either kcl_code or kcl_path must be provided. If kcl_path is provided, it should point to a .kcl file or a directory containing .kcl files.

    Args:
        kcl_code (str | None): The KCL code to format.
        kcl_path (str | None): The path to a KCL file to format. The path should point to a .kcl file or a directory containing a main.kcl file.

    Returns:
        str: Formatted KCL or confirmation that the file was formatted in place.
    """

    logger.info("format_kcl tool called")

    try:
        res = await zoo_format_kcl(kcl_code=kcl_code, kcl_path=kcl_path)
        if isinstance(res, str):
            return res
        else:
            return f"Successfully formatted KCL code at: {kcl_path}"
    except Exception as e:
        raise ToolError(f"There was an error formatting the KCL: {e}") from e


@mcp.tool(title="Check sketch constraints", annotations=_WRITE)
async def get_sketch_constraint_status(
    kcl_code: str | None = None,
    kcl_path: str | None = None,
) -> dict | str:
    """Execute KCL and return a report of sketch constraint status. Either kcl_code or kcl_path must be provided. If kcl_path is provided, it should point to a .kcl file or a directory containing a main.kcl file.

    Opens a hosted Zoo modeling session to generate the report. This can
    consume Zoo API allowance. The session closes after the report is collected.

    Sketches are grouped by constraint status: fully_constrained, under_constrained, over_constrained, and errors.
    Each sketch entry includes the sketch name, status, free_count (under-constrained segments), conflict_count (over-constrained segments), and total_count (total segments analyzed).

    The report also includes kcl_executes_successfully (False when KCL parsing/execution failed before all sketches were analyzed) and kcl_error (None on success, otherwise a dict with phase ("parse" or "execution") and text fields describing the failure). A partial report may still contain sketch entries analyzed prior to the failure.

    Args:
        kcl_code (str | None): The KCL code to check constraints for.
        kcl_path (str | None): The path to a KCL file or directory containing a main.kcl file.

    Returns:
        dict: A report grouping sketches by constraint status.
    """

    logger.info("get_sketch_constraint_status tool called")

    try:
        return await zoo_get_sketch_constraint_status(
            kcl_code=kcl_code, kcl_path=kcl_path
        )
    except Exception as e:
        raise ToolError(f"Failed to get sketch constraint status: {e}") from e


@mcp.tool(title="Render a sketch", annotations=_DESTRUCTIVE_WRITE)
async def visualize_sketch(
    sketch_name: str,
    kcl_code: str | None = None,
    kcl_path: str | None = None,
    output_path: str | None = None,
    instance_index: int | None = None,
) -> ImageContent | str:
    """Render a named 2D KCL sketch as a solver-debug PNG.

    The image shows sketch geometry and solver freedom without requiring an
    existing modeling session. ``sketch_name`` is the sketch's variable name,
    such as ``profile`` in ``profile = sketch(on = XY) { ... }``. Use
    ``get_sketch_constraint_status`` to discover sketch names when needed.
    A completed sketch may still be rendered after a later execution failure.
    A returned PNG does not mean the whole project executes successfully.
    If names repeat (for example, a function called twice), select an
    ``instance_index`` from a fresh constraint report for the same entrypoint.

    Args:
        sketch_name: Variable name of the sketch to render.
        kcl_code: KCL source code containing the sketch.
        kcl_path: Path to a KCL file or project containing ``main.kcl``.
        output_path: If provided, write the PNG to this file or directory and
            return its absolute path. A directory receives ``image.png``. If
            omitted, return the PNG inline as ImageContent.
        instance_index: Zero-based creation order among sketches with this
            name. Omit for a unique name; refresh the report after edits.

    Returns:
        The inline PNG or its saved absolute path.
    """
    logger.info("visualize_sketch tool called for sketch: %s", sketch_name)

    try:
        image = await zoo_visualize_sketch(
            sketch_name=sketch_name,
            kcl_code=kcl_code,
            kcl_path=kcl_path,
            instance_index=instance_index,
        )
        if output_path is not None:
            return save_image_bytes_to_disk(image, output_path, image_format="png")
        return encode_image(image, image_format="png")
    except Exception as e:
        raise ToolError(f"There was an error visualizing the sketch: {e}") from e


@mcp.tool(title="Inspect a face", annotations=_READ_ONLY)
async def get_face_info(
    face_id: UUID,
    session_id: str,
) -> FaceInfo:
    """Get the position, gradient, normal, and center of a face in a modeling session.

    Args:
        face_id: Face UUID, typically obtained from an artifact graph.
        session_id: A modeling session populated by execute_kcl.

    Returns:
        FaceInfo: The face position, gradient, normal, and center. The position is
                  the starting point of the face's outside perimeter in KittyCAD
                  engine space. The center is the geometric center of the face and
                  should generally be preferred over the position.
    """
    logger.info("get_face_info tool called for face_id=%s", face_id)

    return await zoo_face_info(face_id=face_id, session_id=session_id)


@mcp.tool(title="Measure distance between entities", annotations=_READ_ONLY)
async def entity_distance(
    entity_id1: UUID,
    entity_id2: UUID,
    session_id: str,
    on_axis: GlobalAxis | None = None,
) -> EntityGetDistance:
    """Get the minimum and maximum distance between two model entities.

    Args:
        entity_id1: The first entity UUID, typically obtained from an artifact graph.
        entity_id2: The second entity UUID.
        session_id: A modeling session populated by execute_kcl.
        on_axis: Optional global axis for projected distance; omit for Euclidean distance.

    Returns:
        EntityGetDistance: The minimum and maximum distance between the entities.
    """
    logger.info("entity_distance tool called")
    return (
        await _modeling_command(
            ModelingCmd(
                OptionEntityGetDistance(
                    entity_id1=entity_id1,
                    entity_id2=entity_id2,
                    distance_type=DistanceType(
                        OptionOnAxis(axis=on_axis)
                        if on_axis is not None
                        else OptionEuclidean()
                    ),
                )
            ),
            ResponseEntityGetDistance,
            "entity distance",
            session_id,
        )
    ).data


@mcp.tool(title="Set the entity selection filter", annotations=_WRITE)
async def set_selection_filter(
    entity_types: list[EntityType],
    session_id: str,
) -> SetSelectionFilter:
    """Set which model entity types can be added to the "selection set".

    Args:
        entity_types: Entity types permitted by the selection filter.
        session_id: An open modeling session, from start_modeling_session. Required:
                    the filter is scene state and would be discarded without one.

    Returns:
        SetSelectionFilter: Confirmation that the filter was set.
    """
    logger.info("set_selection_filter tool called")
    return (
        await _modeling_command(
            ModelingCmd(OptionSetSelectionFilter(filter=entity_types)),
            ResponseSetSelectionFilter,
            "selection filter",
            session_id,
        )
    ).data


@mcp.tool(title="Select model entities", annotations=_WRITE)
async def select_entities(
    entity_ids: list[UUID],
    session_id: str,
) -> SelectReplace:
    """Replace the "selection set" with the given entities.

    Takes UUIDs exactly as they appear in an artifact graph, and works for faces,
    edges, and solids alike.

    Selected entities render with a distinct color tint and an outline, which is
    considerably more obvious in a `snapshot` than the subtler brightening that
    highlight_set_entities applies. For the strongest emphasis on a face, call
    both this and highlight_set_entities; for an edge use just one, as selection
    overrides the highlight. Follow with `snapshot` (passing zoom=False to keep
    the current camera) to see the result.

    Selections draw through the solid. An entity facing away from the camera
    still renders tinted, seen through the body, so a tinted entity in a
    snapshot is not evidence that it faces the camera: an occluded edge shows
    up as an interior diagonal rather than on the silhouette, and an occluded
    face looks washed out rather than solid. Pick a camera on the same side as
    the entity to see it properly.

    Args:
        entity_ids: Entity UUIDs to select; pass an empty list to clear the selection.
        session_id: An open modeling session, from start_modeling_session. Required:
                    the selection is scene state and would be discarded without one.

    Returns:
        SelectReplace: Confirmation that the selection was replaced.
    """
    logger.info("select_entities tool called")
    return (
        await _modeling_command(
            ModelingCmd(OptionSelectReplace(entities=entity_ids)),
            ResponseSelectReplace,
            "select entities",
            session_id,
        )
    ).data


@mcp.tool(title="Center the camera on the selection", annotations=_WRITE)
async def center_camera_on_selection(
    session_id: str,
    move_vantage: bool = True,
) -> DefaultCameraCenterToSelection:
    """Point the camera at the current "selection set".

    Useful for making a small selection legible, especially an edge: an edge is
    only a pixel or two wide, so centring it helps far more than any change of
    colour. Set the selection first with select_entities.

    Centring moves the camera without re-framing the scene, so parts of the model
    may fall outside the image. Follow with `snapshot` passing zoom=False, since
    zoom=True re-frames the whole scene and undoes the centring.

    Args:
        session_id: An open modeling session, from start_modeling_session. Required:
                    camera position is scene state and would be discarded without one.
        move_vantage: Move the camera's vantage point as well as its target.
                      True (the default) centres the selection most precisely;
                      False re-aims the camera from where it already is.

    Returns:
        DefaultCameraCenterToSelection: Confirmation that the camera was centred.
    """
    logger.info("center_camera_on_selection tool called")
    return (
        await _modeling_command(
            ModelingCmd(
                OptionDefaultCameraCenterToSelection(
                    camera_movement=CameraMovement.VANTAGE
                    if move_vantage
                    else CameraMovement.NONE
                )
            ),
            ResponseDefaultCameraCenterToSelection,
            "camera centering",
            session_id,
        )
    ).data


@mcp.tool(title="Highlight model entities", annotations=_WRITE)
async def highlight_set_entities(
    entity_ids: list[UUID],
    session_id: str,
) -> HighlightSetEntities:
    """Replace the currently highlighted entities. Does NOT modify the "selection set".

    This is a visual command: follow it with the `snapshot` tool, passing the same
    session_id and zoom=False, to see the highlight without moving the camera. It
    highlights edges, surfaces and bodies.

    Highlighting only brightens an entity slightly. select_entities is markedly
    more obvious, tinting the entity and drawing an outline around it. For the
    strongest emphasis on a face, call both; on an edge call only one, because
    selection overrides the highlight. An edge is a pixel or two wide whichever
    you choose, so also consider center_camera_on_selection or a larger
    max_image_dimension to make one legible.

    Highlights draw through the solid, so an entity facing away from the camera
    still renders, seen through the body. A highlighted entity in a snapshot is
    therefore not evidence that it faces the camera; choose a camera on the same
    side as the entity to see it properly.

    Args:
        entity_ids: Entity UUIDs to highlight; pass an empty list to clear highlights.
        session_id: An open modeling session, from start_modeling_session. Required:
                    highlights are scene state and would be discarded without one.

    Returns:
        HighlightSetEntities: Confirmation that the highlights were replaced.
    """
    logger.info("highlight_set_entities tool called")
    return (
        await _modeling_command(
            ModelingCmd(OptionHighlightSetEntities(entities=entity_ids)),
            ResponseHighlightSetEntities,
            "highlight entities",
            session_id,
        )
    ).data


@mcp.tool(title="Get curve endpoints", annotations=_READ_ONLY)
async def curve_get_end_points(
    curve_id: UUID,
    session_id: str,
) -> CurveGetEndPoints:
    """Get the start and end points of a curve entity.

    Args:
        curve_id: Curve UUID, typically obtained from an artifact graph.
        session_id: A modeling session populated by execute_kcl.

    Returns:
        CurveGetEndPoints: The curve's start and end points.
    """
    logger.info("curve_get_end_points tool called")
    return (
        await _modeling_command(
            ModelingCmd(OptionCurveGetEndPoints(curve_id=curve_id)),
            ResponseCurveGetEndPoints,
            "curve endpoints",
            session_id,
        )
    ).data


@mcp.tool(title="Evaluate a point on a path", annotations=_READ_ONLY)
async def engine_util_evaluate_path(
    path_json: str,
    t: float,
    session_id: str,
) -> EngineUtilEvaluatePath:
    """Evaluate a serialized KCL path at parameter t.

    Examples of `path_json`:

    ```json
    {
      "start": {
        "from": [10, 0]
      },
      "value": [
        {
          "type": "Arc",
          "center": [0, 0],
          "radius": 10,
          "angle_range": [0, 90]
        }
      ]
    }
    ```

    ```json
    {
      "start": {
        "from": [0, 0]
      },
      "value": [
        {
          "type": "ToPoint",
          "to": [10, 0]
        },
        {
          "type": "ToPoint",
          "to": [10, 10]
        }
      ]
    }
    ```

    Args:
        path_json: The serialized JSON representation of the KCL sketch or path.
        t: Normalized path parameter, conventionally between 0 and 1.
        session_id: A modeling session populated by execute_kcl.

    Returns:
        EngineUtilEvaluatePath: The position on the path at parameter t.
    """
    logger.info("engine_util_evaluate_path tool called")
    return (
        await _modeling_command(
            ModelingCmd(OptionEngineUtilEvaluatePath(path_json=path_json, t=t)),
            ResponseEngineUtilEvaluatePath,
            "path evaluation",
            session_id,
        )
    ).data


@mcp.tool(title="Identify a curve type", annotations=_READ_ONLY)
async def curve_get_type(
    curve_id: UUID,
    session_id: str,
) -> CurveGetType:
    """Get whether a curve is a line, arc, or NURBS curve.

    Args:
        curve_id: Curve UUID, typically obtained from an artifact graph.
        session_id: A modeling session populated by execute_kcl.

    Returns:
        CurveGetType: The curve's geometric type.
    """
    logger.info("curve_get_type tool called")
    return (
        await _modeling_command(
            ModelingCmd(OptionCurveGetType(curve_id=curve_id)),
            ResponseCurveGetType,
            "curve type",
            session_id,
        )
    ).data


@mcp.tool(title="Measure an edge", annotations=_READ_ONLY)
async def edge_get_length(
    edge_id: UUID,
    session_id: str,
) -> EdgeGetLength:
    """Get the length of an edge entity in the current scene units.

    Args:
        edge_id: Edge UUID, typically obtained from an artifact graph.
        session_id: A modeling session populated by execute_kcl.

    Returns:
        EdgeGetLength: The edge length in the current scene units.
    """
    logger.info("edge_get_length tool called")
    return (
        await _modeling_command(
            ModelingCmd(OptionEdgeGetLength(edge_id=edge_id)),
            ResponseEdgeGetLength,
            "edge length",
            session_id,
        )
    ).data


@mcp.tool(title="List child entity IDs", annotations=_READ_ONLY)
async def entity_get_all_child_uuids(
    entity_id: UUID,
    session_id: str,
) -> EntityGetAllChildUuids:
    """Get all child UUIDs belonging to a scene entity.

    To list a solid's children from a face, call entity_get_parent_id with
    the face UUID and pass the returned entity_id here in the same session.
    An extrusion operation ID from the artifact graph may fail with
    "No such entity exists".

    Args:
        entity_id: Parent entity UUID in the current scene.
        session_id: The session containing that entity.

    Returns:
        EntityGetAllChildUuids: All child entity UUIDs.
    """
    logger.info("entity_get_all_child_uuids tool called")
    return (
        await _modeling_command(
            ModelingCmd(OptionEntityGetAllChildUuids(entity_id=entity_id)),
            ResponseEntityGetAllChildUuids,
            "entity child IDs",
            session_id,
        )
    ).data


@mcp.tool(title="Get an entity’s index within its parent", annotations=_READ_ONLY)
async def entity_get_index(
    entity_id: UUID,
    session_id: str,
) -> EntityGetIndex:
    """Get an entity's index within its parent.

    Args:
        entity_id: Entity UUID, typically obtained from an artifact graph.
        session_id: A modeling session populated by execute_kcl.

    Returns:
        EntityGetIndex: The entity's index within its parent.
    """
    logger.info("entity_get_index tool called")
    return (
        await _modeling_command(
            ModelingCmd(OptionEntityGetIndex(entity_id=entity_id)),
            ResponseEntityGetIndex,
            "entity index",
            session_id,
        )
    ).data


@mcp.tool(title="Get the parent entity ID", annotations=_READ_ONLY)
async def entity_get_parent_id(
    entity_id: UUID,
    session_id: str,
) -> EntityGetParentId:
    """Get the UUID of an entity's parent.

    For a face, pass the returned entity_id to entity_get_all_child_uuids
    to list the parent solid's children in the same session.

    Args:
        entity_id: Child entity UUID, such as a face from the latest artifact graph.
        session_id: The session containing that entity.

    Returns:
        EntityGetParentId: The parent UUID in entity_id.
    """
    logger.info("entity_get_parent_id tool called")
    return (
        await _modeling_command(
            ModelingCmd(OptionEntityGetParentId(entity_id=entity_id)),
            ResponseEntityGetParentId,
            "entity parent ID",
            session_id,
        )
    ).data


@mcp.tool(title="Get sketch path IDs", annotations=_READ_ONLY)
async def entity_get_sketch_paths(
    entity_id: UUID,
    session_id: str,
) -> EntityGetSketchPaths:
    """Get the sketch path UUIDs belonging to an entity.

    Args:
        entity_id: Entity UUID, typically obtained from an artifact graph.
        session_id: A modeling session populated by execute_kcl.

    Returns:
        EntityGetSketchPaths: The sketch path UUIDs belonging to the entity.
    """
    logger.info("entity_get_sketch_paths tool called")
    return (
        await _modeling_command(
            ModelingCmd(OptionEntityGetSketchPaths(entity_id=entity_id)),
            ResponseEntityGetSketchPaths,
            "entity sketch paths",
            session_id,
        )
    ).data


# Shorthands for the two view sets worth asking for by name. Each tiles into a
# 2x2 collage in the order listed.
_CAMERA_VIEW_PRESETS: dict[str, list[str]] = {
    "multiview": ["front", "right", "top", "isometric"],
    "multi_isometric": [
        "isometric_front_right",
        "isometric_front_left",
        "isometric_back_right",
        "isometric_back_left",
    ],
}

# One snapshot per view on a 2x2 grid; more would not fit the collage.
_MAX_CAMERA_VIEWS = 4


def _resolve_camera_view(
    view: str | dict[str, list[float]],
) -> OptionDefaultCameraLookAt:
    """Turn a single named or explicit camera view into a modeling command.

    Named and explicit views share one conversion so the two paths cannot
    disagree about the coordinate frame.
    """
    if isinstance(view, dict):
        try:
            return CameraView.to_kittycad_camera(view)
        except (KeyError, IndexError, TypeError) as e:
            raise ZooMCPException(
                f"Invalid camera view {view}: expected 'up', 'vantage' and "
                f"'center' keys, each a list of 3 numbers ({e})"
            ) from e

    if view not in CameraView.views.value:
        raise ZooMCPException(
            f"Invalid camera view: {view}. Must be one of "
            f"{list(CameraView.views.value.keys())}"
        )
    return CameraView.to_kittycad_camera(CameraView.views.value[view])


def _resolve_camera_views(
    camera_view: str
    | dict[str, list[float]]
    | list[str | dict[str, list[float]]]
    | None,
) -> list[OptionDefaultCameraLookAt] | None:
    """Expand the camera_view argument into the list of views to capture.

    None means the scene's own framing decides, which zoo_snapshot renders
    isometrically when zooming and leaves alone otherwise.
    """
    if camera_view is None:
        return None

    if isinstance(camera_view, str) and camera_view in _CAMERA_VIEW_PRESETS:
        requested: list[str | dict[str, list[float]]] = list(
            _CAMERA_VIEW_PRESETS[camera_view]
        )
    elif isinstance(camera_view, list):
        requested = camera_view
    else:
        requested = [camera_view]

    if not requested:
        return None
    if len(requested) > _MAX_CAMERA_VIEWS:
        raise ZooMCPException(
            f"At most {_MAX_CAMERA_VIEWS} camera views can be captured at "
            f"once, got {len(requested)}"
        )
    return [_resolve_camera_view(view) for view in requested]


@mcp.tool(title="Render a model snapshot", annotations=_DESTRUCTIVE_WRITE)
async def snapshot(
    session_id: str,
    camera_view: str
    | dict[str, list[float]]
    | list[str | dict[str, list[float]]]
    | None = None,
    zoom: bool = True,
    highlight_edges: bool = False,
    max_image_dimension: int = 512,
    padding: float = 0.1,
    output_path: str | None = None,
) -> ImageContent | str:
    """Render an open modeling session as an image.

    Populate the scene first by passing this session_id to execute_kcl. The
    camera always uses an orthographic projection, so measurements read off
    the image are not distorted by perspective.

    Args:
        session_id: A modeling session populated by execute_kcl.
        camera_view: Which view or views to capture. Omit it for a single
                     isometric view. Otherwise one of:

            1. A named view: 'front', 'back', 'left', 'right', 'top',
               'bottom', 'isometric', 'isometric_front_right',
               'isometric_front_left', 'isometric_back_right',
               'isometric_back_left'.

               A named view puts the camera on that axis looking back at the
               origin, matching the app's standard views: 'front' is -Y,
               'back' is +Y, 'left' is -X, 'right' is +X, 'top' is +Z and
               'bottom' is -Z.

               So 'front' shows the face whose outward normal is -Y. The four
               isometric views all look down from above, from (+X, -Y, +Z)
               for 'isometric_front_right', (-X, -Y, +Z) for
               'isometric_front_left', (+X, +Y, +Z) for
               'isometric_back_right' and (-X, +Y, +Z) for
               'isometric_back_left'. Plain 'isometric' is front-right.

            2. A dict with "up", "vantage" and "center" keys, each a list of 3
               floats in model space: "vantage" is the camera position and
               "center" the point it looks at. For example
               {"up": [0, 0, 1], "vantage": [0, -1, 0], "center": [0, 0, 0]}
               looks at the origin from the front, showing the -Y face.

               With zoom=True only the direction from "center" to "vantage"
               matters, because zooming to fit sets the distance: [0, -1, 0]
               and [0, -200, 0] frame identically. "up" must not be parallel
               to that direction.

            3. 'multiview' for a 2x2 collage of front (top left), right (top
               right), top (bottom left) and isometric (bottom right).

            4. 'multi_isometric' for a 2x2 collage of the front-right (top
               left), front-left (top right), back-right (bottom left) and
               back-left (bottom right) isometric views.

            5. A list of up to 4 names and/or dicts, tiled in the order given.

        zoom: Zoom to fit before capturing each view. Leave True unless you
              have positioned the session's camera yourself; a freshly
              executed scene is not framed, so zoom=False renders the model
              only a few pixels wide.
        highlight_edges: Whether rendered edges should be outlined. Default is
                         False so that entities highlighted with
                         highlight_set_entities are obvious in the image.
        max_image_dimension: Maximum width or height of the returned JPEG.
        padding: Fraction of the frame left as margin when zooming to fit.
        output_path: If provided, the snapshot is written to disk and the
                     absolute file path is returned instead of the image. May
                     be a file path (e.g. '/path/to/image.jpg') or a directory
                     (in which case the file is named 'image.jpg'). If
                     omitted, the image is returned inline as an ImageContent.
                     The file is always JPEG data whatever extension is given,
                     so prefer '.jpg' to avoid writing a JPEG named '.png'.

    Returns:
        ImageContent | str: The snapshot as an inline image when output_path is
                            omitted; otherwise the absolute path to the saved file.
    """
    logger.info("snapshot tool called")

    try:
        views = _resolve_camera_views(camera_view)
    except ZooMCPException as error:
        raise ToolError(str(error)) from error
    image = await zoo_snapshot(
        session_id=session_id,
        views=views,
        max_image_dimension=max_image_dimension,
        padding=padding,
        zoom=zoom,
        highlight_edges=highlight_edges,
    )
    if output_path is not None:
        return save_image_bytes_to_disk(image, output_path)
    return encode_image(image)


@mcp.tool(title="Lint and fix KCL", annotations=_DESTRUCTIVE_WRITE)
async def lint_and_fix_kcl(
    kcl_code: str | None = None,
    kcl_path: str | None = None,
) -> tuple[str, list[str]]:
    """Lint and fix KCL code given a string of KCL code or a path to a KCL project. Either kcl_code or kcl_path must be provided. If kcl_path is provided, it should point to a .kcl file or a directory containing .kcl files.

    Args:
        kcl_code (str | None): The KCL code to lint and fix.
        kcl_path (str | None): The path to a KCL file to lint and fix. The path should point to a .kcl file or a directory containing a main.kcl file.

    Returns:
        tuple[str, list[str]]: If kcl_code is provided, it returns a tuple containing the fixed KCL code and a list of unfixed lints.
                               If kcl_path is provided, it returns a tuple containing a success message and a list of unfixed lints for each file in the project.
    """

    logger.info("lint_and_fix_kcl tool called")

    try:
        res, lints = zoo_lint_and_fix_kcl(kcl_code=kcl_code, kcl_path=kcl_path)
        if isinstance(res, str):
            return res, lints
        else:
            return f"Successfully linted and fixed KCL code at: {kcl_path}", lints
    except Exception as e:
        raise ToolError(f"There was an error linting and fixing the KCL: {e}") from e


class MockExecuteKclOutput(TypedDict):
    result: tuple[bool, str]


@mcp.tool(title="Check KCL with mock execution", annotations=_READ_ONLY)
async def mock_execute_kcl(
    kcl_code: str | None = None,
    kcl_path: str | None = None,
) -> Annotated[CallToolResult, MockExecuteKclOutput]:
    """Mock execute KCL code given a string of KCL code or a path to a KCL project. Either kcl_code or kcl_path must be provided. If kcl_path is provided, it should point to a .kcl file or a directory containing a main.kcl file.

    Args:
        kcl_code (str | None): The KCL code to mock execute.
        kcl_path (str | None): The path to a KCL file to mock execute. The path should point to a .kcl file or a directory containing a main.kcl file.

    Returns:
        A success flag and diagnostic message. Failed preflight sets the MCP
        error flag and keeps the diagnostics. Warnings alone are successful.
    """

    logger.info("mock_execute_kcl tool called")

    try:
        ok, message = await zoo_mock_execute_kcl(kcl_code=kcl_code, kcl_path=kcl_path)
    except Exception as e:
        raise ToolError(f"Failed to mock execute KCL code: {e}") from e

    # Keep both the existing text blocks and the structured preflight result.
    return CallToolResult(
        content=[
            TextContent(type="text", text=json.dumps(ok)),
            TextContent(type="text", text=message),
        ],
        structured_content={"result": [ok, message]},
        is_error=not ok,
    )


async def _catalog_guidelines(
    topics: set[str], max_results: int | None
) -> dict[str, object]:
    """Keep live, authenticated catalog answers out of the shared FAQ index."""
    catalogs = [
        ("material", "materials", zoo_list_manufacturing_materials),
        ("finish", "finishes", zoo_list_manufacturing_finishes),
    ]
    requested = [(name, load) for topic, name, load in catalogs if topic in topics]
    source = "Zoo Factory API"
    try:
        get_client_config()
    except ValueError:
        tools = " and ".join(f"list_manufacturing_{name}" for name, _ in requested)
        return {
            "source": source,
            "results": [],
            "message": f"Sign in to Zoo and use {tools} for current availability.",
        }

    results = []
    for name, load in requested[:max_results]:
        entries = await load()
        results.append(
            {
                "question": f"What {name} are available?",
                "answer": ", ".join(entries)
                if entries
                else f"No {name} are currently listed.",
            }
        )
    return {"source": source, "results": results}


@mcp.tool(title="Get Zoo CNC manufacturing guidelines", annotations=_PUBLIC_LOOKUP)
async def get_manufacturing_guidelines(
    query: str = "", max_results: int | None = None
) -> dict[str, object]:
    """Get CNC design guidance from Zoo's public manufacturing FAQ without a login.

    Start with no arguments to get all design guidelines, especially when
    checking a part's dimensions, thread sizes, or several features together.
    Compare the part's specifications with the published ranges.

    For a single topic, use query with keywords such as "maximum part size"
    or "thread sizes". Exact dimensions or designations like "M6" may miss
    a range. Searches return the top three matches by default. Set a positive
    max_results to limit either response. This tool does not inspect a model.
    For current availability, use list_manufacturing_materials or
    list_manufacturing_finishes directly. Catalog-only queries here also use
    the Factory API and require Zoo login.

    Raises:
        ToolError: The FAQ or requested Factory catalog could not be fetched.
    """
    if max_results is not None and max_results < 1:
        raise ToolError("max_results must be positive")
    if topics := catalog_topics(query):
        return await _catalog_guidelines(topics, max_results)
    await _ensure_index(ManufacturingDocs)
    return lookup_guidelines(query, max_results)


@mcp.tool(title="List manufacturing materials", annotations=_READ_ONLY)
async def list_manufacturing_materials() -> list[str]:
    """List materials currently available at Zoo Factory. Requires Zoo login."""
    logger.info("list_manufacturing_materials tool called")
    return await zoo_list_manufacturing_materials()


@mcp.tool(title="List manufacturing finishes", annotations=_READ_ONLY)
async def list_manufacturing_finishes() -> list[str]:
    """List finishes currently available at Zoo Factory. Requires Zoo login.

    The catalog does not specify which materials support each finish.
    """
    logger.info("list_manufacturing_finishes tool called")
    return await zoo_list_manufacturing_finishes()


@mcp.tool(title="List organization datasets", annotations=_READ_ONLY)
async def list_org_datasets() -> list[dict]:
    """List the datasets available to the user's organization.

    Only datasets the organization has enabled for lookup are listed; datasets
    excluded from lookup (for example while their conversions are still being
    worked on) are omitted and should not be searched.

    Each dataset has a UUID `id`, a human-readable `name`, and an optional
    `description`. Use the `id` as the `dataset_id` argument to
    `search_org_dataset_semantic`.

    Returns:
        A list of {"id": str, "name": str, "description": str | None}
        entries.
    """

    logger.info("list_org_datasets tool called")

    try:
        return await zoo_list_org_datasets()
    except Exception as e:
        raise ToolError(f"There was an error listing org datasets: {e}") from e


@mcp.tool(title="List organization skills", annotations=_READ_ONLY)
async def list_org_skills() -> list[dict]:
    """List the skills available to the user's organization.

    Each skill has a UUID `id`, a human-readable `name`, a `description`, and a
    `markdown` body containing the skill's full content.

    Returns:
        A list of {"id": str, "name": str, "description": str, "markdown": str}
        entries.
    """

    logger.info("list_org_skills tool called")

    try:
        return await zoo_list_org_skills()
    except Exception as e:
        raise ToolError(f"There was an error listing org skills: {e}") from e


CloudLimit: TypeAlias = Annotated[int, Field(strict=True, ge=1, le=100)]


@mcp.tool(title="Search a dataset by meaning", annotations=_READ_ONLY)
async def search_org_dataset_semantic(
    dataset_id: UUID,
    query: str,
    limit: CloudLimit | None = None,
) -> list[dict]:
    """Semantic-search a dataset for samples relevant to the query.

    Embeds the query with the org-dataset embedding model and returns the top
    chunk matches ranked by cosine similarity.

    Args:
        dataset_id: The UUID of the dataset to search (from `list_org_datasets`).
        query (str): The natural-language query to embed and search with.
        limit (int | None): Optional maximum number of matches, from 1 to 100.

    Returns:
        A list of match dicts (source_file_path, content, similarity, chunk_index, conversion_id).
    """

    logger.info("search_org_dataset_semantic tool called for dataset_id=%s", dataset_id)

    if not query.strip():
        raise ToolError("query must not be empty")
    try:
        return await zoo_search_org_dataset_semantic(
            dataset_id=dataset_id, query=query, limit=limit
        )
    except Exception as e:
        raise ToolError(
            f"There was an error searching dataset {dataset_id}: {e}"
        ) from e


@mcp.tool(title="List KCL documentation topics", annotations=_PUBLIC_LOOKUP)
async def list_kcl_docs() -> dict | str:
    """List all available KCL documentation topics organized by category.

    Returns a dictionary with the following categories:
    - kcl-lang: KCL language documentation (syntax, types, functions, etc.)
    - kcl-std-functions: Standard library function documentation
    - kcl-std-types: Standard library type documentation
    - kcl-std-consts: Standard library constants documentation
    - kcl-std-modules: Standard library module documentation

    Each category contains a list of documentation file paths that can be
    retrieved using get_kcl_doc().

    Returns:
        dict: Categories mapped to lists of available documentation paths.

    Raises:
        ToolError: Documentation could not be fetched; the call can be retried.
    """
    logger.info("list_kcl_docs tool called")
    try:
        await _ensure_index(KCLDocs)
        return list_available_docs()
    except Exception as e:
        logger.error("list_kcl_docs tool called with error: %s", e)
        raise ToolError(f"There was an error listing KCL documentation: {e}") from e


@mcp.tool(title="Search KCL documentation", annotations=_PUBLIC_LOOKUP)
async def lookup_kcl_docs(
    query: str, max_results: int = 3, max_chars: int = 3000
) -> dict[str, object]:
    """Look up compact KCL reference sections. Prefer this for initial docs lookup.

    Matches symbols, titles, headings, and keywords. Returns source paths and
    nonempty sections with complete examples and table rows when they fit.
    max_chars is a shared budget for Markdown content across all results
    (metadata is additional). Tables may omit rows within this budget. Truncated
    results can be expanded with get_kcl_doc(path). Both limits must be positive.
    """
    if max_results < 1 or max_chars < 1:
        raise ToolError("max_results and max_chars must be positive")
    try:
        await _ensure_index(KCLDocs)
        return lookup_docs(query, max_results, max_chars)
    except Exception as error:
        raise ToolError(f"Could not look up KCL documentation: {error}") from error


@mcp.tool(title="Read a KCL reference page", annotations=_PUBLIC_LOOKUP)
async def get_kcl_doc(doc_path: str) -> str:
    """Get the full content of a specific KCL documentation file.

    Prefer lookup_kcl_docs first; fetch a full page when more detail is needed.
    Use list_kcl_docs() to see available documentation paths, or
    lookup_kcl_docs() to find relevant documentation by symbol or topic.

    Args:
        doc_path (str): The path to the documentation file
            (e.g., "docs/kcl-lang/functions" or
            "docs/kcl-std/functions/std-sketch-extrude")

    Returns:
        str: The full Markdown content of the documentation file.

    Raises:
        ToolError: The page was not found or could not be fetched.
    """
    logger.info("get_kcl_doc tool called for path: %s", doc_path)
    try:
        await _ensure_index(KCLDocs)
        content = get_doc_content(doc_path)
    except Exception as e:
        logger.error("get_kcl_doc tool called with error: %s", e)
        raise ToolError(f"There was an error retrieving KCL documentation: {e}") from e
    if content is None:
        raise ToolError(
            f"Documentation not found: {doc_path}. Use list_kcl_docs() to see available paths."
        )
    return content


SampleLimit: TypeAlias = Annotated[int, Field(strict=True, ge=1, le=100)]


@mcp.tool(title="List public KCL samples", annotations=_PUBLIC_LOOKUP)
async def list_kcl_samples(
    limit: SampleLimit = 20,
    page_token: str | None = None,
) -> SamplePage:
    """Browse public Aquarium projects in project ID order.

    Use search_kcl_samples for a specific topic. To continue browsing, pass
    next_page as page_token until next_page is null.

    Args:
        limit: Number of samples per page, from 1 to 100 (default 20).
        page_token: Continuation from the previous page. Omit for the first page.

    Returns:
        result contains each sample's name (the project ID for get_kcl_sample),
        title, description, and multipleFiles. The listing has no file counts,
        so multipleFiles is false until get_kcl_sample downloads the project.
        next_page is the continuation token or null on the final page.
    """
    logger.info("list_kcl_samples tool called")
    try:
        await _ensure_index(KCLSamples)
        return list_available_samples(limit, page_token)
    except Exception as e:
        logger.error("list_kcl_samples tool called with error: %s", e)
        raise ToolError(f"There was an error listing KCL samples: {e}") from e


@mcp.tool(title="Search public KCL samples", annotations=_PUBLIC_LOOKUP)
async def search_kcl_samples(query: str, max_results: SampleLimit = 5) -> list[dict]:
    """Search KCL samples by keyword.

    Search public project titles, descriptions and IDs. Return matches
    ranked by relevance, or an empty list when no samples match.

    Args:
        query (str): A nonblank, case-insensitive search query.
        max_results (int): Maximum number of matches, from 1 to 100 (default 5).

    Returns:
        list[dict]: List of search results, each containing:
            - name: The public project ID (use with get_kcl_sample)
            - title: Human-readable title
            - description: Brief description of the sample
            - multipleFiles: Whether the sample contains multiple KCL files.
              Best-effort hint only — see list_kcl_samples for the full
              caveat. Call get_kcl_sample if you need a reliable answer.
            - match_count: Number of matches across the title, description and ID
            - excerpt: A relevant excerpt with the match in context

    Raises:
        ToolError: The inputs are invalid or the sample index could not be fetched.
    """
    if not query.strip():
        raise ToolError("query must not be empty")
    logger.info("search_kcl_samples tool called with query: %s", query)
    try:
        await _ensure_index(KCLSamples)
        return search_samples(query, max_results)
    except Exception as e:
        logger.error("search_kcl_samples tool called with error: %s", e)
        raise ToolError(f"There was an error searching KCL samples: {e}") from e


@mcp.tool(title="Read a public KCL sample", annotations=_PUBLIC_LOOKUP)
async def get_kcl_sample(sample_name: str) -> SampleData | str:
    """Get the full content of a specific KCL sample including all files.

    Downloads a public Aquarium project and retrieves its KCL files with
    their project-relative paths, including files in subdirectories.

    Use list_kcl_samples() to see available sample names, or
    search_kcl_samples() to find samples by keyword.

    Args:
        sample_name (str): The public project ID returned by list_kcl_samples()
            or search_kcl_samples().

    Returns:
        SampleData | str: A SampleData dictionary containing:
            - name: The public project ID
            - title: Human-readable title
            - description: Brief description
            - multipleFiles: Whether the sample contains multiple files.
              Reliable here (unlike in list_kcl_samples / search_kcl_samples),
              because this tool downloads the project and counts its KCL files.
            - files: List of SampleFile dictionaries, each with a project-relative
              'filename' and its 'content'

    Raises:
        ToolError: The sample was not found or could not be fetched.
    """
    logger.info("get_kcl_sample tool called for sample: %s", sample_name)
    try:
        await _ensure_index(KCLSamples)
        sample = await get_sample_content(sample_name)
    except Exception as e:
        logger.error("get_kcl_sample tool called with error: %s", e)
        raise ToolError(f"There was an error retrieving KCL sample: {e}") from e
    if sample is None:
        raise ToolError(
            f"Sample not found: {sample_name}. Use list_kcl_samples() to see available samples."
        )
    return sample


@mcp.tool(title="List cloud libraries", annotations=_READ_ONLY)
async def list_cloud_libraries(
    limit: CloudLimit = 20, page_token: str | None = None
) -> dict:
    """List personal libraries and active-organization libraries, including all creation sources.

    Continue with next_page as page_token, even when a page has no items.
    Unassigned projects have no named library; use list_cloud_projects for them.
    """
    try:
        return await cloud_libraries.list_cloud_libraries(limit, page_token)
    except ZooMCPException as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(title="List cloud projects", annotations=_READ_ONLY)
async def list_cloud_projects(
    library_id: str | None = None,
    scope: Literal["personal", "organization"] | None = None,
    unassigned: bool = False,
    limit: CloudLimit = 20,
    page_token: str | None = None,
) -> dict:
    """Browse cloud projects and return cloud:<uuid> project_id values for filesystem tools.

    Use library_id alone or scope/unassigned without library_id. Keep filters
    unchanged while continuing with next_page as page_token.
    """
    try:
        return await cloud_libraries.list_cloud_projects(
            library_id, scope, unassigned, limit, page_token
        )
    except ZooMCPException as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(title="Search cloud projects", annotations=_READ_ONLY)
async def search_cloud_projects(
    query: str, library_id: str | None = None, limit: CloudLimit = 10
) -> dict:
    """Search project titles/descriptions/filenames in the caller's active organization.

    Source contents and personal projects are not searched. library_id optionally
    restricts to one organization library. Search indexing is asynchronous.
    Results describe version_id at search time; filesystem tools read current files.
    """
    try:
        return await cloud_libraries.search_cloud_projects(query, library_id, limit)
    except ZooMCPException as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool(title="Write a cloud project file", annotations=_DESTRUCTIVE_WRITE)
async def project_write_file(
    project_id: str,
    path: str,
    contents: str | bytes,
    encoding: Literal["utf-8", "base64"] | None = None,
    max_project_bytes: int = MAX_PROJECT_BYTES,
    expected_revision: str | None = None,
) -> dict:
    """Write a file in a cloud:<uuid> project; its parent must exist.

    Uses the Zoo Projects API (https://zoo.dev/docs/developer-tools/api/projects).
    Without encoding, bytes are written unchanged and strings use UTF-8.
    Explicit encoding applies to strings: utf-8 for text or base64 for binary
    data over JSON MCP transports. Replaces the file if present, including
    the project's declared KCL entrypoint, which may be nested or custom-named.
    Without expected_revision, conflicts refresh and reapply this write.
    max_project_bytes bounds total uncompressed project bytes (default 256 MiB).
    Returns acknowledged project metadata plus the normalized path, contents,
    and encoding. Text uses UTF-8; raw bytes and base64 inputs return base64.
    Pass expected_revision from a read to reject stale edits, including changes
    during upload. A rejected write is not reapplied to a newer revision.
    This guards the project's content revision. Generated previews such as
    thumbnail.png can change within that revision.
    """
    if isinstance(contents, bytes) and encoding is not None:
        raise ZooMCPException("Omit encoding when contents are raw bytes")
    if encoding == "base64":
        try:
            contents = base64.b64decode(contents, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ZooMCPException(
                "contents must be valid base64 when encoding is base64"
            ) from exc
    return await ProjectFileSystem(
        project_id, max_project_bytes, expected_revision=expected_revision
    ).write_file(path, contents)


@mcp.tool(title="Create a cloud project directory", annotations=_WRITE)
async def project_mkdir(
    project_id: str,
    path: str,
    max_project_bytes: int = MAX_PROJECT_BYTES,
    expected_revision: str | None = None,
) -> dict:
    """Create a cloud project directory using a zero-byte .empty file.

    Uses the Zoo Projects API (https://zoo.dev/docs/developer-tools/api/projects).
    The parent must exist and the target must not exist. The visible .empty
    marker may remain after files are added. Default project limit: 256 MiB.
    Pass expected_revision from a read to reject stale edits, including changes
    during upload. A rejected write is not reapplied to a newer revision.
    This guards the project's content revision. Generated previews such as
    thumbnail.png can change within that revision.
    """
    return await ProjectFileSystem(
        project_id, max_project_bytes, expected_revision=expected_revision
    ).mkdir(path)


@mcp.tool(
    title="Delete a cloud project file or directory", annotations=_DESTRUCTIVE_WRITE
)
async def project_rm(
    project_id: str,
    path: str,
    max_project_bytes: int = MAX_PROJECT_BYTES,
    expected_revision: str | None = None,
) -> dict:
    """Remove a cloud project file or directory recursively, without globbing.

    Uses the Zoo Projects API (https://zoo.dev/docs/developer-tools/api/projects).
    Cannot remove the root, the declared KCL entrypoint, or a directory
    containing it. Without expected_revision,
    conflicts remove the latest contents beneath the path, including new files.
    Default total uncompressed project limit: 256 MiB.
    Pass expected_revision from a read to reject stale edits, including changes
    during upload. A rejected write is not reapplied to a newer revision.
    This guards the project's content revision. Generated previews such as
    thumbnail.png can change within that revision.
    """
    return await ProjectFileSystem(
        project_id, max_project_bytes, expected_revision=expected_revision
    ).rm(path)


@mcp.tool(
    title="Copy a cloud project file or directory", annotations=_DESTRUCTIVE_WRITE
)
async def project_cp(
    project_id: str,
    source: str,
    destination: str,
    max_project_bytes: int = MAX_PROJECT_BYTES,
    expected_revision: str | None = None,
) -> dict:
    """Copy a file or directory within a cloud:<uuid> project in one upload.

    An existing destination directory receives the source basename. Existing
    files may be replaced, except the declared KCL entrypoint. Directory
    collisions are errors.
    Without expected_revision, conflicts refresh and reapply.
    Default total project limit: 256 MiB.
    Pass expected_revision from a read to reject stale edits, including changes
    during upload. A rejected write is not reapplied to a newer revision.
    This guards the project's content revision. Generated previews such as
    thumbnail.png can change within that revision.
    """
    return await ProjectFileSystem(
        project_id, max_project_bytes, expected_revision=expected_revision
    ).cp(source, destination)


@mcp.tool(
    title="Move a cloud project file or directory", annotations=_DESTRUCTIVE_WRITE
)
async def project_mv(
    project_id: str,
    source: str,
    destination: str,
    max_project_bytes: int = MAX_PROJECT_BYTES,
    expected_revision: str | None = None,
) -> dict:
    """Move a file or directory within a cloud project in one replacement upload.

    Uses project_cp destination rules. Cannot move the root, the declared KCL
    entrypoint or its parents, or overwrite the entrypoint.
    Without expected_revision, conflicts refresh and reapply
    against the latest contents.
    Default total uncompressed project limit: 256 MiB.
    Pass expected_revision from a read to reject stale edits, including changes
    during upload. A rejected write is not reapplied to a newer revision.
    This guards the project's content revision. Generated previews such as
    thumbnail.png can change within that revision.
    """
    return await ProjectFileSystem(
        project_id, max_project_bytes, expected_revision=expected_revision
    ).mv(source, destination)


@mcp.tool(title="Check cloud project path access", annotations=_READ_ONLY)
async def project_access(
    project_id: str,
    path: str = ".",
    max_project_bytes: int = MAX_PROJECT_BYTES,
) -> dict:
    """Get current project access capabilities for an existing path.

    Uses the Zoo Projects API (https://zoo.dev/docs/developer-tools/api/projects).
    Requires a cloud:<uuid> project ID and the caller's Zoo credentials.
    Default total uncompressed project limit: 256 MiB.
    """
    return await ProjectFileSystem(project_id, max_project_bytes).access(path)


@mcp.tool(title="Inspect a cloud project path", annotations=_READ_ONLY)
async def project_stat(
    project_id: str,
    path: str = ".",
    max_project_bytes: int = MAX_PROJECT_BYTES,
) -> dict:
    """Get cloud project file metadata or an inferred directory's kind and path.

    Directory-specific IDs, timestamps, sizes, and hashes are null because the
    API stores files. Includes the project revision for a subsequent mutation's
    expected_revision. Default total uncompressed project limit: 256 MiB.
    The revision tracks project content; generated previews such as thumbnail.png
    can change within that revision.
    """
    return await ProjectFileSystem(project_id, max_project_bytes).stat(path)


@mcp.tool(title="List a cloud project directory", annotations=_READ_ONLY)
async def project_readdir(
    project_id: str,
    path: str = ".",
    max_project_bytes: int = MAX_PROJECT_BYTES,
) -> dict:
    """List immediate cloud directory children as {files: [metadata, ...]}.

    Uses the Zoo Projects API (https://zoo.dev/docs/developer-tools/api/projects).
    Requires a cloud:<uuid> project ID. Includes the project revision for a
    subsequent mutation's expected_revision.
    Default total uncompressed project limit: 256 MiB.
    The revision tracks project content; generated previews such as thumbnail.png
    can change within that revision.
    """
    return await ProjectFileSystem(project_id, max_project_bytes).readdir(path)


@mcp.tool(title="Read a cloud project file", annotations=_READ_ONLY)
async def project_read_file(
    project_id: str,
    path: str,
    encoding: Literal["utf-8", "base64"] = "utf-8",
    max_project_bytes: int = MAX_PROJECT_BYTES,
) -> dict:
    """Read a cloud project file as UTF-8 text or base64-encoded binary data.

    Uses the Zoo Projects API (https://zoo.dev/docs/developer-tools/api/projects).
    Returns {contents: str, encoding: str, revision: str}. Downloads only the
    requested file from the current content revision. Generated previews such as
    thumbnail.png can change within that revision. Default total project limit:
    256 MiB.
    """
    content, revision = await ProjectFileSystem(
        project_id, max_project_bytes
    ).read_file(path, encoding="utf-8" if encoding == "utf-8" else None)
    return {**project_file_contents(content), "revision": revision}


@mcp.tool(title="Create a cloud project", annotations=_WRITE)
async def create_cloud_project(
    title: str, library_id: str | None = None
) -> CreatedCloudProject:
    """Create a private Zoo cloud project with a starter main.kcl.

    Supply a nonblank title and, optionally, the UUID of an accessible personal
    or active-organization library. Omit library_id to create an unassigned
    personal project. Pass the returned cloud:<uuid> project_id directly to
    project_read_file, project_write_file, or other project filesystem tools.
    """
    return await zoo_create_cloud_project(title, library_id)


def _shutdown_on_signal(signum: int, _frame: FrameType | None) -> None:
    """Turn a termination signal into the interrupt the server unwinds on."""
    logger.info("Received signal %s, shutting down MCP server...", signum)
    raise KeyboardInterrupt


def _abort_modeling_sessions_at_exit() -> None:
    """Best-effort fallback for exits outside the MCPServer lifespan."""
    _abort_all_modeling_sessions()


def install_shutdown_handlers() -> None:
    """Make the server close its modeling sessions on the way out."""
    try:
        signal.signal(signal.SIGTERM, _shutdown_on_signal)
    except ValueError:
        # Only the main thread may install handlers; elsewhere the embedding
        # application owns signal disposition.
        logger.debug("Not on the main thread, leaving signal handlers alone")

    atexit.register(_abort_modeling_sessions_at_exit)


def main():
    parser = argparse.ArgumentParser(description="Zoo MCP server")
    commands = parser.add_subparsers(dest="command")
    auth_parser = commands.add_parser("auth", help="Manage local Zoo device login")
    auth_parser.add_argument("action", choices=("login", "status", "logout"))
    auth_parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Print the verification URL without opening it",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport (default: stdio)",
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="HTTP bind address (default: 127.0.0.1)"
    )
    parser.add_argument(
        "--port", type=int, default=8000, help="HTTP port (default: 8000)"
    )
    args = parser.parse_args()
    if args.command == "auth":
        try:
            auth_command(args.action, browser=not args.no_browser)
        except (LoginError, OSError) as error:
            sys.exit(
                str(error)
                if isinstance(error, LoginError)
                else "Could not update saved Zoo MCP login."
            )
        except KeyboardInterrupt:
            sys.exit(130)
        sys.exit()

    logger.info("Starting MCP server with %s transport...", args.transport)
    install_shutdown_handlers()
    if args.transport == "streamable-http":
        mcp.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
