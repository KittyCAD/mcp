"""Offline tests use real glTF bytes and mesh booleans with a fake Engine."""

import json
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import msgpack
import pytest
import trimesh
import trimesh.exchange.gltf
from mcp.types import CallToolResult

from zoo_mcp import ZooMCPException, interference, zoo_tools
from zoo_mcp.server import mcp
from zoo_mcp.utils.kcl_project import load_kcl_project


def scene(nodes, mesh=None):
    shape = mesh if mesh is not None else trimesh.creation.box([0.01] * 3)
    data = trimesh.exchange.gltf.export_gltf(trimesh.Scene(shape), embed_buffers=True)
    doc = json.loads(data["model.gltf"])
    doc["nodes"] = [{"mesh": 0, "name": name, **props} for name, props in nodes.items()]
    doc["scenes"] = [{"nodes": list(range(len(nodes)))}]
    return doc


ABC = {
    "A": {},
    "B": {"translation": [0.008, 0.001, 0.001]},
    "C": {"translation": [0.03, 0, 0]},
}


@pytest.fixture
def check(tmp_path):
    (tmp_path / "main.kcl").write_text('import "part.kcl"')
    (tmp_path / "part.kcl").write_text("x = 1")
    project = load_kcl_project(tmp_path)

    def run(doc, **kwargs):
        return interference.analyze_interference(
            json.dumps(doc).encode(),
            project=project,
            artifact_graph={"map": {}},
            **kwargs,
        )

    return run


def test_all_pairs_order_repeat_and_groups(check):
    doc = scene(ABC)
    report = check(doc)
    assert check(scene(dict(reversed(list(ABC.items()))))) == check(doc) == report
    assert report["complete"] and report["pair_count"] == 3
    assert report["counts"] == {"overlap": 1, "separated": 2}
    ids = {b["name"]: b["id"] for b in report["bodies"]}
    (hit,) = [p for p in report["pairs"] if p["status"] == "overlap"]
    a, b, c = [ids[name] for name in "ABC"]
    assert {hit["a"], hit["b"]} == {a, b}
    assert hit["volume_mm3"] == pytest.approx(162)
    assert check(doc, body_ids=[b, a, b], expected_revision=report["revision"])[
        "pairs"
    ] == [hit]
    cross = check(doc, body_ids=[a, b], against_ids=[b, c])
    assert cross["scope"] == "selected" and cross["pairs"] == report["pairs"]
    assert check(doc, body_ids=[c], against_ids=[a, b])["counts"] == {"separated": 2}


@pytest.mark.parametrize("offset", [0.01, 0.0100005, 0.0099995])
def test_touch_and_both_sides_of_guard_band(check, offset):
    report = check(scene({"A": {}, "B": {"translation": [offset, 0, 0]}}))
    assert report["counts"] == {"ambiguous": 1} and not report["complete"]


def test_containment_and_mirrored_instance(check):
    report = check(scene({"A": {}, "B": {"scale": [-0.4, 0.4, 0.4]}}))
    assert report["pairs"][0]["volume_mm3"] == pytest.approx(64)


def test_nested_rotation_and_translation(check):
    doc = scene(
        {"A": {}, "B": {"translation": [0.002, 0, 0], "scale": [0.4, 0.2, 0.2]}}
    )
    doc["nodes"].append(
        {
            "children": [1],
            "rotation": [0, 0, 2**-0.5, 2**-0.5],
            "translation": [0.005, 0, 0],
        }
    )
    doc["scenes"][0]["nodes"] = [0, 2]
    assert check(doc)["pairs"][0]["volume_mm3"] == pytest.approx(8)


def test_overlapping_bounds_are_only_candidates(check):
    cylinders = scene(
        {"A": {}, "B": {"translation": [0.008, 0.008, 0]}},
        trimesh.creation.cylinder(0.005, 0.01, sections=64),
    )
    pair = check(cylinders)["pairs"][0]
    assert pair["status"] == "separated" and pair["method"] == "mesh_distance"


def test_partial_open_mesh_retains_other_hit(check):
    doc = scene(ABC)
    doc["meshes"].append(
        {"primitives": [{"attributes": {"POSITION": 1}, "indices": 2}]}
    )
    doc["accessors"].append({**doc["accessors"][0], "count": 3})
    doc["nodes"][2]["mesh"] = 1
    report = check(doc)
    assert report["counts"] == {"overlap": 1, "uncheckable": 2}
    assert not report["complete"]


def test_invalid_inputs_and_stale_dependency(check, tmp_path):
    doc = scene(ABC)
    for options in (
        {"body_ids": []},
        {"against_ids": ["missing"]},
        {"body_ids": ["unknown"]},
        {"tolerance_mm": float("nan")},
        {"expected_revision": "old"},
    ):
        with pytest.raises(ValueError):
            check(doc, **options)
    with pytest.raises(ValueError, match="distinct pairs"):
        check(scene({"A": {}}))
    oversized = check(scene({str(i): {} for i in range(33)}))
    assert not oversized["complete"] and oversized["counts"] == {"skipped": 528}
    assert len(oversized["bodies"]) == 33 and not oversized["pairs"]
    external = scene(ABC)
    external["buffers"][0]["uri"] = "file:///outside"
    with pytest.raises(ValueError, match="embedded"):
        check(external)
    (tmp_path / "part.kcl").write_text("x = 2")
    with pytest.raises(ValueError, match="changed"):
        check(doc)


@pytest.mark.asyncio
async def test_mcp_execution_and_binary_export_share_a_private_connection(
    monkeypatch, tmp_path
):
    entry = tmp_path / "main.kcl"
    entry.write_text("x = 1")
    socket = AsyncMock()
    requests = []

    async def send(message):
        requests.append(json.loads(message))

    async def recv():
        req = requests[-1]
        if len(requests) == 1:
            return json.dumps(
                {
                    "request_id": req["request_id"],
                    "success": True,
                    "resp": {
                        "type": "exec_kcl_project",
                        "data": {"result": {"Ok": {"artifact_graph": {"map": {}}}}},
                    },
                }
            )
        return msgpack.packb(
            {
                "request_id": UUID(req["cmd_id"]).bytes,
                "success": True,
                "resp": {
                    "type": "export",
                    "data": {
                        "files": [
                            {
                                "name": "model.gltf",
                                "contents": json.dumps(scene(ABC)).encode(),
                            }
                        ]
                    },
                },
            }
        )

    socket.send.side_effect = send
    socket.recv.side_effect = recv
    monkeypatch.setattr(zoo_tools, "_new_zoo_client", MagicMock())
    opened = AsyncMock(return_value=socket)
    monkeypatch.setattr(zoo_tools, "_open_modeling_websocket", opened)
    previous = zoo_tools._modeling_session
    response = await mcp.call_tool("check_interference", {"path": str(tmp_path)})
    assert isinstance(response, CallToolResult)
    assert response.structured_content and response.structured_content["counts"] == {
        "overlap": 1,
        "separated": 2,
    }
    assert previous is zoo_tools._modeling_session
    assert requests[0]["project"]["files"] == [
        {"path": "main.kcl", "contents": list(b"x = 1")}
    ]
    assert (
        requests[1]["cmd"]["type"] == "export3d"
        and requests[1]["cmd"]["format"]["include_uuids"]
    )
    assert entry.read_text() == "x = 1"
    socket.close.assert_awaited_once()
    with pytest.raises(ZooMCPException, match="Stale"):
        await zoo_tools.zoo_check_interference(entry, expected_revision="old")
    opened.assert_awaited_once()


def test_failure_is_local_to_one_pair(monkeypatch, check):
    compare = interference._compare
    attempts = 0

    def flaky(a, b, tolerance):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("failed boolean")
        return compare(a, b, tolerance)

    monkeypatch.setattr(interference, "_compare", flaky)
    report = check(scene(ABC))
    assert not report["complete"] and report["counts"]["uncheckable"] == 1
    assert len(report["pairs"]) == attempts == 3


def test_unrepresented_solid_fails_closed(check):
    doc = scene(ABC)
    doc["extensions"] = {interference.BREP: {"solids": [{"mesh": 0}]}}
    with pytest.raises(ValueError, match="Incomplete"):
        check(doc)


@pytest.mark.asyncio
async def test_engine_failure_closes_socket_without_export(monkeypatch, tmp_path):
    (tmp_path / "main.kcl").write_text("x = 1")
    socket = AsyncMock()
    socket.recv.return_value = json.dumps(
        {"success": False, "errors": [{"message": "execution failed"}]}
    )
    monkeypatch.setattr(zoo_tools, "_new_zoo_client", MagicMock())
    monkeypatch.setattr(
        zoo_tools, "_open_modeling_websocket", AsyncMock(return_value=socket)
    )
    with pytest.raises(ZooMCPException, match="execution failed"):
        await zoo_tools.zoo_check_interference(tmp_path)
    socket.send.assert_awaited_once()
    socket.close.assert_awaited_once()
