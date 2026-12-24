"""Read-only interference screening on one embedded Engine glTF snapshot."""

import base64
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations, product
from typing import Any

import numpy as np
import trimesh
from manifold3d import Error, Manifold, Mesh64

from zoo_mcp.utils.kcl_project import CapturedKclProject, load_kcl_project

BREP = "KITTYCAD_boundary_representation"
MAX_BYTES = 64 * 1024 * 1024
MAX_TRIANGLES = 500_000
MAX_BODIES = 256
MAX_PAIRS = 512


@dataclass
class _Body:
    id: str
    name: str
    solid: Manifold | None
    source: list[int] | None
    error: str | None = None


def _at(items: list, index: int) -> Any:
    if type(index) is not int or not 0 <= index < len(items):
        raise ValueError("Invalid glTF reference")
    return items[index]


def _transform(node: dict) -> np.ndarray:
    if "matrix" in node:
        if any(k in node for k in ("rotation", "translation", "scale")):
            raise ValueError("Conflicting node transforms")
        matrix = np.array(node["matrix"], dtype=float).reshape(4, 4, order="F")
    else:
        q = np.array(node.get("rotation", [0, 0, 0, 1]), dtype=float)
        if q.shape != (4,) or not np.isclose(q @ q, 1):
            raise ValueError("Invalid node rotation")
        matrix = trimesh.transformations.quaternion_matrix(np.roll(q, 1))
        matrix[:3, :3] *= node.get("scale", [1, 1, 1])
        matrix[:3, 3] = node.get("translation", [0, 0, 0])
    if (
        not np.isfinite(matrix).all()
        or not np.array_equal(matrix[3], [0, 0, 0, 1])
        or np.linalg.det(matrix[:3, :3]) == 0
    ):
        raise ValueError("Invalid glTF transform")
    return matrix


def _source_hint(solid: dict, brep: dict, artifacts: dict) -> list[int] | None:
    """Only attribute a single unambiguous sweep in the entrypoint."""
    spans = set()
    for shell, *_ in solid.get("shells", []):
        for face, *_ in _at(brep["shells"], shell)["faces"]:
            uid = (
                _at(brep["faces"], face)
                .get("extras", {})
                .get("KITTYCAD", {})
                .get("uuid")
            )
            sweep = artifacts.get(uid, {}).get("sweepId")
            span = artifacts.get(sweep, {}).get("codeRef", {}).get("range")
            if isinstance(span, list) and len(span) == 3 and span[2] == 0:
                spans.add(tuple(span[:2]))
    return list(spans.pop()) if len(spans) == 1 else None


def _bodies(contents: bytes, artifacts: dict) -> list[_Body]:
    """Keep each mesh occurrence separate. Never resolve external URIs."""
    if len(contents) > MAX_BYTES:
        raise ValueError("Embedded glTF exceeds 64 MiB")
    doc = json.loads(contents)
    if (
        doc["asset"]["version"] != "2.0"
        or doc.get("animations")
        or doc.get("skins")
        or set(doc.get("extensionsRequired", [])) - {BREP}
    ):
        raise ValueError("Expected a static Engine glTF 2.0 scene")
    buffers = []
    for buf in doc["buffers"]:
        header, sep, encoded = buf["uri"].partition(";base64,")
        if not sep or not header.startswith("data:"):
            raise ValueError("Expected embedded buffers")
        data = base64.b64decode(encoded + "=" * (-len(encoded) % 4), validate=True)
        if len(data) != buf["byteLength"]:
            raise ValueError("Truncated glTF buffer")
        buffers.append(data)

    def read(index: int, positions: bool) -> np.ndarray:
        acc = _at(doc["accessors"], index)
        view = _at(doc["bufferViews"], acc["bufferView"])
        data = _at(buffers, view["buffer"])
        types = {5126: "<f4"} if positions else {5121: "u1", 5123: "<u2", 5125: "<u4"}
        dtype = np.dtype(types[acc["componentType"]])
        n = acc["count"]
        width = 3 if positions else 1
        size = dtype.itemsize * width
        stride = view.get("byteStride", size)
        start, offset = view.get("byteOffset", 0), acc.get("byteOffset", 0)
        if (
            acc.get("normalized")
            or "sparse" in acc
            or acc["type"] != ("VEC3" if positions else "SCALAR")
            or not 0 < n <= 3 * MAX_TRIANGLES
            or min(start, offset) < 0
            or stride < size
            or offset + (n - 1) * stride + size > view["byteLength"]
            or start + view["byteLength"] > len(data)
        ):
            raise ValueError("Invalid or unsupported mesh accessor")
        return np.ndarray(
            (n, width),
            dtype,
            buffer=data,
            offset=start + offset,
            strides=(stride, dtype.itemsize),
        )

    brep = doc.get("extensions", {}).get(BREP, {})
    scene = _at(doc["scenes"], doc.get("scene", 0))
    stack = [(idx, np.eye(4)) for idx in scene["nodes"]]
    visited = set()
    referenced_solids = set()
    result = []
    triangles = 0
    duplicates = Counter()
    while stack:
        idx, parent = stack.pop()
        if idx in visited or len(visited) >= 10_000:
            raise ValueError("Invalid or oversized scene tree")
        visited.add(idx)
        node = _at(doc["nodes"], idx)
        matrix = parent @ _transform(node)
        stack.extend((i, matrix) for i in node.get("children", []))
        if "EXT_mesh_gpu_instancing" in node.get("extensions", {}):
            raise ValueError("GPU instances are unsupported")
        ref = node.get("extensions", {}).get(BREP, {}).get("solid")
        record = {} if ref is None else _at(brep["solids"], ref)
        if ref is not None:
            referenced_solids.add(ref)
        mesh_id = node.get("mesh", record.get("mesh"))
        if mesh_id is None and ref is None:
            continue
        if ref is not None and record.get("mesh") != mesh_id:
            raise ValueError("Missing or inconsistent solid mesh")
        if len(result) >= MAX_BODIES:
            raise ValueError("Scene exceeds body limit")
        mesh = _at(doc["meshes"], mesh_id)
        chunks = []
        for primitive in mesh["primitives"]:
            if (
                primitive.get("mode", 4) != 4
                or primitive.get("targets")
                or primitive.get("extensions")
            ):
                raise ValueError("Expected static triangle lists")
            positions = read(primitive["attributes"]["POSITION"], True)
            indices = (
                read(primitive["indices"], False).ravel()
                if "indices" in primitive
                else np.arange(len(positions))
            )
            triangles += len(indices) // 3
            if (
                len(indices) % 3
                or triangles > MAX_TRIANGLES
                or np.max(indices) >= len(positions)
            ):
                raise ValueError("Invalid or oversized triangle list")
            chunks.append(positions[indices])
        # Weld only identical coordinates within this occurrence, across face
        # primitives. A tolerance weld could seal holes or join distinct solids.
        vertices, inverse = np.unique(np.vstack(chunks), axis=0, return_inverse=True)
        faces = inverse.reshape(-1, 3)
        if np.linalg.det(matrix[:3, :3]) < 0:
            faces = faces[:, ::-1]
        # glTF Y-up metres to Zoo Z-up millimetres.
        world = vertices @ matrix[:3, :3].T + matrix[:3, 3]
        points = world[:, [0, 2, 1]] * [1000.0, -1000.0, 1000.0]
        if not np.isfinite(points).all():
            raise ValueError("Non-finite mesh")
        # Geometry-based selectors survive node reordering and regenerated UUIDs.
        key = hashlib.sha256(points.tobytes() + faces.tobytes()).hexdigest()[:16]
        duplicates[key] += 1
        body = _Body(
            f"{key}-{duplicates[key]}",
            str(node.get("name") or mesh.get("name") or "")[:96],
            None,
            _source_hint(record, brep, artifacts),
        )
        try:
            manifold = Manifold(
                Mesh64(
                    np.ascontiguousarray(points),
                    np.ascontiguousarray(faces, dtype=np.uint64),
                )
            )
            if (
                manifold.status() != Error.NoError
                or manifold.is_empty()
                or not math.isfinite(manifold.volume())
                or manifold.volume() <= 0
            ):
                body.error = "Expected a closed, consistently oriented solid"
            else:
                body.solid = manifold
        except (ValueError, RuntimeError):
            body.error = "Mesh construction failed"
        result.append(body)
    if len(referenced_solids) != len(brep.get("solids", [])):
        raise ValueError("Incomplete scene. Some B-rep solids have no mesh occurrence.")
    return result


def _compare(a: Manifold, b: Manifold, tolerance: float) -> dict:
    box_a, box_b = np.array(a.bounding_box()), np.array(b.bounding_box())
    lower = np.maximum(box_a[:3], box_b[:3]) - np.minimum(box_a[3:], box_b[3:])
    if lower.max() > tolerance:
        return {"status": "separated", "method": "bounds"}
    common = a ^ b
    if common.status() != Error.NoError:
        return {"status": "uncheckable", "reason": "Intersection failed"}
    if not common.is_empty():
        volume, area = common.volume(), common.surface_area()
        if not (
            math.isfinite(volume) and math.isfinite(area) and volume > 0 and area > 0
        ):
            return {"status": "uncheckable", "reason": "Invalid intersection"}
        # For thin sheets 2V/A approximates thickness. This conservative
        # screening heuristic is not a penetration depth measurement.
        status = "overlap" if 2 * volume > tolerance * area else "ambiguous"
        return {"status": status, "volume_mm3": volume, "method": "mesh_boolean"}
    # min_gap clips at search_length, so never report it as exact clearance.
    gap = a.min_gap(b, 2 * tolerance)
    if not math.isfinite(gap) or gap < 0:
        return {"status": "uncheckable", "reason": "Invalid mesh distance"}
    if gap <= tolerance:
        return {
            "status": "ambiguous",
            "reason": "Possible contact or sub-tolerance gap",
        }
    return {"status": "separated", "method": "mesh_distance"}


def analyze_interference(
    gltf: bytes,
    *,
    project: CapturedKclProject,
    artifact_graph: dict,
    body_ids: list[str] | None = None,
    against_ids: list[str] | None = None,
    tolerance_mm: float = 0.001,
    expected_revision: str | None = None,
) -> dict[str, Any]:
    """Screen unordered pairs from one captured execution, failing closed on stale input."""
    revision = project.fingerprint()
    if expected_revision is not None and expected_revision != revision:
        raise ValueError("Stale revision. Rerun on the current project.")
    if not math.isfinite(tolerance_mm) or not 0 < tolerance_mm <= 1000:
        raise ValueError("Expected a finite tolerance in (0, 1000] mm")
    bodies = {b.id: b for b in _bodies(gltf, artifact_graph.get("map", {}))}
    if (against_ids is not None and body_ids is None) or not set(
        (body_ids or []) + (against_ids or [])
    ) <= bodies.keys():
        raise ValueError("Provide valid body_ids before selecting against_ids")
    left = sorted(bodies) if body_ids is None else sorted(set(body_ids))
    candidates = (
        combinations(left, 2)
        if against_ids is None
        else product(left, set(against_ids))
    )
    pairs = sorted({(min(a, b), max(a, b)) for a, b in candidates if a != b})
    if not pairs:
        raise ValueError("Expected one or more distinct pairs")
    # Return the inventory so callers can split large selections without
    # interpreting a truncated list as exhaustive.
    over_limit = len(pairs) > MAX_PAIRS
    results = []
    for a, b in [] if over_limit else pairs:
        first, second = bodies[a].solid, bodies[b].solid
        if first is None or second is None:
            result = {"status": "uncheckable", "reason": "Invalid input solid"}
        else:
            try:
                result = _compare(first, second, tolerance_mm)
            except (RuntimeError, ValueError, ArithmeticError):
                result = {"status": "uncheckable", "reason": "Mesh comparison failed"}
        results.append({"a": a, "b": b, **result})
    if (
        load_kcl_project(project.source_root / project.entrypoint).fingerprint()
        != revision
    ):
        raise ValueError("Project changed during analysis. Discard results and rerun.")
    counts = Counter(r["status"] for r in results)
    if over_limit:
        counts["skipped"] = len(pairs)
    complete = not (over_limit or counts["uncheckable"] or counts["ambiguous"])
    return {
        "revision": revision,
        "entrypoint": project.entrypoint,
        "method": "mesh_screen",
        "limit": f"Select at most {MAX_PAIRS} pairs per check" if over_limit else None,
        "tolerance_mm": tolerance_mm,
        "scope": "all" if body_ids is None else "selected",
        "complete": complete,
        "pair_count": len(pairs),
        "counts": dict(counts),
        "bodies": [
            {
                "id": b.id,
                "name": b.name,
                "entrypoint_bytes": b.source,
                "error": b.error,
                "bounds_mm": list(b.solid.bounding_box())
                if b.solid is not None
                else None,
            }
            for b in sorted(bodies.values(), key=lambda b: b.id)
        ],
        "pairs": results,
    }
