"""Read and publish immutable artifacts attached to saved cloud project versions."""

import asyncio
import base64
import hashlib
import io
import json
import os
import stat
import tempfile
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, BinaryIO
from unicodedata import category
from uuid import UUID

import httpx
from kittycad import AsyncKittyCAD
from kittycad._io_types import SyncUpload
from kittycad.exceptions import KittyCADAPIError
from kittycad.models import (
    ArtifactUploadSpec,
    CreateArtifactsRequest,
    ProjectArtifact,
    ProjectArtifactResultsPage,
)
from pydantic import BaseModel, ConfigDict, Field

from zoo_mcp import ZooMCPException
from zoo_mcp.api_call_events import api_operation
from zoo_mcp.utils.async_utils import run_blocking
from zoo_mcp.utils.file_utils import publish_exclusive
from zoo_mcp.zoo_tools import _new_zoo_client, parse_cloud_project_id

_INLINE_BYTES = 256 * 1024
_UPLOAD_BYTES = 64 * 1024 * 1024
_METADATA_BYTES = 16 * 1024
_TIMEOUT_SECONDS = 300
_CHECK_PUBLICATION = (
    "List artifacts for this version before retrying to avoid duplicates."
)


class ProjectArtifactUpload(BaseModel):
    """One artifact to publish. Supply exactly one source of bytes."""

    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, Field(min_length=1, max_length=255)]
    kind: Annotated[str, Field(pattern=r"^[a-z0-9_.-]{1,64}$")]
    content_type: Annotated[
        str, Field(min_length=1, description="MIME type of the contents.")
    ]
    metadata: dict[str, Any] = Field(default_factory=dict)
    content_base64: str | None = Field(default=None, description="Inline base64 bytes.")
    source_path: str | None = Field(
        default=None, min_length=1, description="A file on the MCP server."
    )


class CreatedProjectArtifacts(BaseModel):
    items: list[ProjectArtifact]


class DownloadedProjectArtifact(BaseModel):
    artifact: ProjectArtifact
    content_base64: str | None = None
    destination: str | None = None


@asynccontextmanager
async def _artifact_client(
    *, publishing: bool = False
) -> AsyncGenerator[AsyncKittyCAD]:
    try:
        client = _new_zoo_client()
    except ValueError as exc:
        raise ZooMCPException(str(exc)) from exc

    uncertain = f" {_CHECK_PUBLICATION}" if publishing else ""
    try:
        async with client, asyncio.timeout(_TIMEOUT_SECONDS):
            client.get_http_client().follow_redirects = False
            yield client
    except KittyCADAPIError as exc:
        status = exc.status_code
        message = {
            400: "The Project Artifacts API rejected the request",
            401: "Project artifacts require a valid Zoo user session",
            403: "The caller lacks permission to access or publish these artifacts",
            404: "The project, saved version, or artifact is missing or inaccessible",
            413: "The Project Artifacts API rejected the upload size",
            429: "Project artifact requests are rate limited",
        }.get(status, "Project Artifacts API request failed")
        raise ZooMCPException(
            f"{message} (HTTP {status})." + (uncertain if status >= 500 else "")
        ) from exc
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise ZooMCPException(
            f"Project artifacts request timed out.{uncertain}"
        ) from exc
    except httpx.RequestError as exc:
        raise ZooMCPException(f"Project artifacts transfer failed.{uncertain}") from exc
    except ValueError as exc:
        raise ZooMCPException(
            f"Invalid response from the Project Artifacts API.{uncertain}"
        ) from exc


@api_operation
async def list_project_artifacts(
    project_id: str,
    version_id: UUID,
    limit: Annotated[int, Field(strict=True, ge=1, le=100)] = 10,
    page_token: str | None = None,
) -> ProjectArtifactResultsPage:
    """List artifact metadata for one saved cloud project version, newest first.

    Use project_id (cloud:<uuid>) and revision from list_cloud_projects, or the
    exact UUID from saved-version metadata as version_id. Pass next_page back
    as page_token with the same project and version to fetch the next page.
    Use an item's id as artifact_id for get_project_artifact or download_project_artifact.
    """
    project = parse_cloud_project_id(project_id)
    async with _artifact_client() as client:
        page = await client.projects.list_project_artifacts_page(
            project, version_id, limit=limit, page_token=page_token
        )
        if page is None or len(page.items) > limit:
            raise ZooMCPException(
                "Invalid artifact page from the Project Artifacts API."
            )
        return page


async def _get_artifact(
    client: AsyncKittyCAD, project: UUID, version_id: UUID, artifact_id: UUID
) -> ProjectArtifact:
    artifact = await client.projects.get_project_artifact(
        project, version_id, artifact_id
    )
    if artifact is None or (artifact.project_id, artifact.version_id, artifact.id) != (
        project,
        version_id,
        artifact_id,
    ):
        raise ZooMCPException(
            "The API response did not identify the requested artifact."
        )
    return artifact


@api_operation
async def get_project_artifact(
    project_id: str, version_id: UUID, artifact_id: UUID
) -> ProjectArtifact:
    """Get metadata, checksum and provenance for one artifact. Use the item id from
    list_project_artifacts with the same cloud:<uuid> project_id and saved version_id.
    """
    project = parse_cloud_project_id(project_id)
    async with _artifact_client() as client:
        return await _get_artifact(client, project, version_id, artifact_id)


async def _stream_contents(
    client: AsyncKittyCAD, artifact: ProjectArtifact, output: BinaryIO
) -> None:
    digest = hashlib.sha256()
    length = 0
    async with client.projects.download_project_artifact(
        artifact.project_id, artifact.version_id, artifact.id
    ) as response:
        async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
            length += len(chunk)
            if length > artifact.byte_size:
                raise ZooMCPException("Artifact contents exceed the declared size.")
            digest.update(chunk)
            await run_blocking(output.write, chunk)
    if length != artifact.byte_size or digest.hexdigest() != artifact.sha256:
        raise ZooMCPException("Artifact contents failed size or SHA-256 verification.")


@api_operation
async def download_project_artifact(
    project_id: str,
    version_id: UUID,
    artifact_id: UUID,
    destination: Annotated[str, Field(min_length=1)] | None = None,
) -> DownloadedProjectArtifact:
    """Download exact artifact bytes. Use the item id from list_project_artifacts
    with the same cloud:<uuid> project_id and saved version_id.

    Omit destination for base64 output up to 256 KiB of raw contents. To save
    larger artifacts, choose a new file path on the MCP server with an existing
    parent directory. Hosted destinations are paths within the worker workspace.
    """
    project = parse_cloud_project_id(project_id)
    if destination is not None and "\x00" in destination:
        raise ZooMCPException("The download destination is not a valid path.")
    target = Path(destination).absolute() if destination is not None else None
    try:
        if target is not None and (target.exists() or target.is_symlink()):
            raise FileExistsError
        async with _artifact_client() as client:
            artifact = await _get_artifact(client, project, version_id, artifact_id)
            if target is None:
                if artifact.byte_size > _INLINE_BYTES:
                    raise ZooMCPException(
                        "Artifact exceeds the 256 KiB inline limit. Supply a destination on the MCP server."
                    )
                with io.BytesIO() as output:
                    await _stream_contents(client, artifact, output)
                    return DownloadedProjectArtifact(
                        artifact=artifact,
                        content_base64=base64.b64encode(output.getvalue()).decode(
                            "ascii"
                        ),
                    )

            with tempfile.TemporaryDirectory(dir=target.parent) as directory:
                staged = Path(directory) / "artifact"
                with staged.open("wb") as output:
                    await _stream_contents(client, artifact, output)
                publish_exclusive(staged, target)
            return DownloadedProjectArtifact(artifact=artifact, destination=str(target))
    except FileExistsError as exc:
        raise ZooMCPException("The download destination already exists.") from exc
    except OSError as exc:
        raise ZooMCPException(
            "Could not write the download destination on the MCP server."
        ) from exc


def _read_source(path: str, remaining: int) -> bytes:
    try:
        # A nonblocking open lets the regular-file check reject named pipes.
        with open(
            path,
            "rb",
            opener=lambda name, flags: os.open(
                name, flags | getattr(os, "O_NONBLOCK", 0)
            ),
        ) as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ZooMCPException(
                    "Artifact source_path must point to a regular file on the MCP server."
                )
            if info.st_size <= remaining:
                data = source.read(remaining + 1)
                if len(data) <= remaining:
                    return data
    except (OSError, ValueError) as exc:
        raise ZooMCPException(
            "Could not read artifact source_path on the MCP server."
        ) from exc
    raise ZooMCPException("Artifact batch exceeds the 64 MiB upload limit.")


def _prepare_upload(
    artifacts: list[ProjectArtifactUpload],
) -> tuple[CreateArtifactsRequest, dict[str, SyncUpload]]:
    specs: list[ArtifactUploadSpec] = []
    attachments: dict[str, SyncUpload] = {}
    total_bytes = inline_bytes = 0
    for item in artifacts:
        name = item.name
        if (
            name in attachments
            or name in (".", "..")
            or len(name.encode("utf-8")) > 255
            or any(char in '/\\"' or category(char) == "Cc" for char in name)
        ):
            raise ZooMCPException(
                "Artifact names must be unique filenames of 1 to 255 bytes."
            )
        try:
            metadata_bytes = json.dumps(
                item.metadata,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
        except (ValueError, TypeError) as exc:
            raise ZooMCPException("Artifact metadata must be a JSON object.") from exc
        if len(metadata_bytes) > _METADATA_BYTES:
            raise ZooMCPException(
                "Artifact metadata exceeds the 16 KiB limit per item."
            )

        if (item.source_path is None) == (item.content_base64 is None):
            raise ZooMCPException(
                "Supply exactly one of content_base64 or source_path per artifact."
            )
        if item.content_base64 is not None:
            remaining = _INLINE_BYTES - inline_bytes
            if len(item.content_base64) > 4 * ((remaining + 2) // 3):
                raise ZooMCPException(
                    "Artifact batch exceeds the 256 KiB inline upload limit."
                )
            try:
                data = base64.b64decode(item.content_base64, validate=True)
            except ValueError as exc:
                raise ZooMCPException(
                    "Artifact content_base64 is invalid base64."
                ) from exc
            inline_bytes += len(data)
            if inline_bytes > _INLINE_BYTES:
                raise ZooMCPException(
                    "Artifact batch exceeds the 256 KiB inline upload limit."
                )
        else:
            assert item.source_path is not None
            data = _read_source(item.source_path, _UPLOAD_BYTES - total_bytes)
        total_bytes += len(data)
        if total_bytes > _UPLOAD_BYTES:
            raise ZooMCPException("Artifact batch exceeds the 64 MiB upload limit.")
        attachments[name] = data
        specs.append(
            ArtifactUploadSpec(
                name=name,
                kind=item.kind,
                content_type=item.content_type,
                metadata=item.metadata,
            )
        )
    return CreateArtifactsRequest(artifacts=specs), attachments


@api_operation
async def create_project_artifacts(
    project_id: str,
    version_id: UUID,
    artifacts: Annotated[
        list[ProjectArtifactUpload], Field(min_length=1, max_length=32)
    ],
) -> CreatedProjectArtifacts:
    """Publish up to 32 artifacts atomically to one saved cloud project version.

    Use project_id (cloud:<uuid>) and the exact version UUID, such as revision
    from list_cloud_projects or the ID from saved-version metadata. Each item
    takes content_base64 or source_path on the MCP server. Inline contents can
    total up to 256 KiB, and all files combined can total up to 64 MiB. Metadata
    is a JSON object of up to 16 KiB per item. Zoo records uploader provenance
    and attaches the outputs to the supplied saved version.
    If a response is lost, list artifacts for the same version before retrying.
    """
    project = parse_cloud_project_id(project_id)
    body, attachments = await run_blocking(_prepare_upload, artifacts)
    async with _artifact_client(publishing=True) as client:
        created = await client.projects.create_project_artifacts(
            project, version_id, body=body, file_attachments=attachments
        )
        if (
            created is None
            or len(created) != len(attachments)
            or {item.name for item in created} != attachments.keys()
            or any(
                (item.project_id, item.version_id) != (project, version_id)
                for item in created
            )
        ):
            raise ZooMCPException(
                f"Could not confirm artifact publication. {_CHECK_PUBLICATION}"
            )
        return CreatedProjectArtifacts(items=created)
