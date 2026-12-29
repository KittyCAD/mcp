import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult
from pytest_httpx import HTTPXMock

from zoo_mcp import server
from zoo_mcp.api_call_events import capture_api_call_events
from zoo_mcp.client_config import ZooClientConfig, use_client_config
from zoo_mcp.manufacturing_docs import ManufacturingDocs
from zoo_mcp.server import mcp


@pytest.fixture(autouse=True)
def factory_config(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ManufacturingDocs, "_instance", None)
    monkeypatch.setattr(ManufacturingDocs, "_init_lock", None)
    monkeypatch.setattr(server, "_index_tasks", {})
    with use_client_config(ZooClientConfig("test-token", "https://api.example.test/")):
        yield


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("catalog", "first"),
    [("materials", "6061 Aluminum"), ("finishes", "Anodized")],
)
async def test_factory_catalog(httpx_mock: HTTPXMock, catalog: str, first: str) -> None:
    name = f"list_manufacturing_{catalog}"
    tool = next(tool for tool in await mcp.list_tools() if tool.name == name)
    assert tool.annotations and tool.annotations.read_only_hint
    assert tool.description and "Zoo Factory" in tool.description

    httpx_mock.add_response(
        json={"items": [{"name": first}], "next_page": "more"},
        headers={"x-api-call-id": "first-page"},
    )
    httpx_mock.add_response(json={"items": [{"name": "Other"}]})
    with capture_api_call_events() as events:
        result = await mcp.call_tool(name, arguments={})
    assert [event.operation for event in events] == [f"zoo_{name}"]
    assert isinstance(result, CallToolResult)
    assert result.structured_content == {"result": [first, "Other"]}

    requests = httpx_mock.get_requests()
    assert [r.url.params.get("page_token") for r in requests] == [None, "more"]
    for request in requests:
        assert request.method == "GET"
        assert request.url.host == "api.example.test"
        assert request.url.path == f"/user/factory/{catalog}"
        assert request.headers["Authorization"] == "Bearer test-token"


@pytest.mark.asyncio
async def test_factory_empty_catalog(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(json={"items": []})
    result = await mcp.call_tool("list_manufacturing_finishes", arguments={})
    assert isinstance(result, CallToolResult)
    assert result.structured_content == {"result": []}


@pytest.mark.asyncio
async def test_factory_catalog_failure_does_not_return_partial_results(
    httpx_mock: HTTPXMock,
) -> None:
    httpx_mock.add_response(json={"items": [{"name": "Aluminum"}], "next_page": "more"})
    httpx_mock.add_response(status_code=403, json={"message": "private details"})
    with pytest.raises(ToolError, match="HTTP 403") as error:
        await mcp.call_tool("list_manufacturing_materials", arguments={})
    assert "private details" not in str(error.value)


@pytest.mark.asyncio
async def test_factory_catalog_requires_credentials(httpx_mock: HTTPXMock) -> None:
    with (
        use_client_config(ZooClientConfig("")),
        pytest.raises(ToolError, match="requires a token"),
    ):
        await mcp.call_tool("list_manufacturing_finishes", arguments={})
    assert not httpx_mock.get_requests()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("query", "limit", "catalogs"),
    [
        ("What materials can I choose?", None, ["materials"]),
        ("available finishes", None, ["finishes"]),
        ("Materials and finishes", None, ["materials", "finishes"]),
        ("materials and finishes", 1, ["materials"]),
    ],
)
async def test_catalog_guidelines_skip_faq(
    httpx_mock: HTTPXMock, query: str, limit: int | None, catalogs: list[str]
) -> None:
    for catalog in catalogs:
        httpx_mock.add_response(
            url=f"https://api.example.test/user/factory/{catalog}?limit=100",
            json={"items": [{"name": f"Live {catalog}"}]},
        )
    result = await mcp.call_tool(
        "get_manufacturing_guidelines", arguments={"query": query, "max_results": limit}
    )
    assert isinstance(result, CallToolResult) and result.structured_content
    assert result.structured_content["source"] == "Zoo Factory API"
    assert [item["answer"] for item in result.structured_content["results"]] == [
        f"Live {catalog}" for catalog in catalogs
    ]
    assert ManufacturingDocs._instance is None
    assert not server._index_tasks


@pytest.mark.asyncio
async def test_catalog_guidelines_without_login_do_not_fetch_faq(
    httpx_mock: HTTPXMock,
) -> None:
    with use_client_config(ZooClientConfig("")):
        result = await mcp.call_tool(
            "get_manufacturing_guidelines", arguments={"query": "material"}
        )
    assert isinstance(result, CallToolResult) and result.structured_content
    assert not result.structured_content["results"]
    assert "list_manufacturing_materials" in result.structured_content["message"]
    assert not httpx_mock.get_requests()


@pytest.mark.asyncio
async def test_catalog_guidelines_never_fall_back_to_cached_availability(
    httpx_mock: HTTPXMock,
) -> None:
    httpx_mock.add_response(url="https://zoo.dev/faqs.yaml", text=_FAQ)
    await mcp.call_tool("get_manufacturing_guidelines", arguments={})
    httpx_mock.add_response(
        url="https://api.example.test/user/factory/finishes?limit=100",
        status_code=403,
        json={"message": "private details"},
    )
    with pytest.raises(ToolError, match="HTTP 403"):
        await mcp.call_tool(
            "get_manufacturing_guidelines", arguments={"query": "finishes"}
        )


_FAQ = """
pages:
  manufacturing:
    - category: General Overview
      questions:
        - question: What can I make with Zoo Manufacturing?
          answer: |-
            We offer quick-turn CNC machining.

            **Before you submit**

            - Upload a STEP or KCL model.

            - For threaded holes, attach a PDF showing the thread locations.

            - Check that the part fits the 12”x12”x6” work space.

            - Use a minimum corner radius of 1/16”.
              Pocket depth must not exceed 2”.

            - Use drilled holes at least 1/16” wide and at most five diameters deep.

            - Check tool access. Inaccessible overhangs and enclosed voids cannot be machined.
    - category: Capabilities and Limitations
      questions:
        - question: How large can my part be?
          answer: The maximum part size is 12 by 12 by 6 inches.
        - question: Can you machine sharp inside corners?
          answer: The internal corner radius depends on pocket depth and tool access.
        - question: What tolerance should I design for?
          answer: Standard tolerance is ±0.005 inch. Add requests in job submission notes.
        - question: How thin can walls be?
          answer: Wall thickness depends on wall height and tolerance.
    - category: Holes and Threads
      questions:
        - question: How deep can a drilled hole be?
          answer: Maximum drilling depth is five times the diameter.
        - question: Which thread sizes are available?
          answer: Metric M2 through M12.
    - category: Materials and Finishes
      questions:
        - question: What materials can I choose?
          answer: Aluminum.
        - question: What finishes are available?
          answer: Polished.
        - question: What are the types of aluminum?
          answer: Choose 6061 for general-purpose parts.
    - category: Pricing Billing and Payment
      questions:
        - question: What does aluminum cost?
          answer: Not design guidance.
"""


@pytest.mark.asyncio
async def test_guidelines_list_public_faq_without_login(
    httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "get_manufacturing_guidelines"
    monkeypatch.setattr(server, "_init_kcl_indexes", AsyncMock())
    monkeypatch.setattr(server, "start_saved_login", Mock(return_value=None))
    httpx_mock.add_response(url="https://zoo.dev/faqs.yaml", text=_FAQ)
    async with server._lifespan(mcp):
        with use_client_config(ZooClientConfig("")):
            tool = next(tool for tool in await mcp.list_tools() if tool.name == name)
            assert tool.annotations and tool.annotations.read_only_hint
            assert tool.annotations.open_world_hint is True
            assert tool.description and "no arguments" in tool.description
            assert not httpx_mock.get_requests()
            result, limited = await asyncio.gather(
                mcp.call_tool(name, arguments={}),
                mcp.call_tool(name, arguments={"max_results": 1}),
            )
        assert ManufacturingDocs._instance is not None
        assert ManufacturingDocs not in server._index_tasks
    assert ManufacturingDocs._instance is None
    assert not server._index_tasks

    assert isinstance(result, CallToolResult) and result.structured_content
    guide = result.structured_content
    assert guide["source"] == "https://zoo.dev/manufacturing#faq"
    assert len(guide["results"]) == 8
    overview = guide["results"][0]
    assert overview["question"] == "What can I make with Zoo Manufacturing?"
    answer = overview["answer"]
    assert "12”x12”x6” work space" in answer
    assert "minimum corner radius of 1/16”." in answer
    assert "Pocket depth must not exceed 2”." in answer
    assert "drilled holes at least 1/16” wide and at most five diameters deep" in answer
    assert "Inaccessible overhangs and enclosed voids cannot be machined." in answer
    assert guide["results"][-1]["answer"] == "Choose 6061 for general-purpose parts."
    answers = {item["answer"] for item in guide["results"]}
    assert answers.isdisjoint({"Aluminum.", "Polished."})
    assert isinstance(limited, CallToolResult) and limited.structured_content
    assert limited.structured_content["results"] == guide["results"][:1]
    (request,) = httpx_mock.get_requests()
    assert "authorization" not in request.headers


@pytest.mark.asyncio
async def test_guideline_search_ranking_scope_and_cache(httpx_mock: HTTPXMock) -> None:
    httpx_mock.add_response(url="https://zoo.dev/faqs.yaml", text=_FAQ)

    async def search(query, limit=3):
        result = await mcp.call_tool(
            "get_manufacturing_guidelines",
            arguments={"query": query, "max_results": limit},
        )
        assert isinstance(result, CallToolResult) and result.structured_content
        return result.structured_content["results"]

    with use_client_config(ZooClientConfig("")):
        assert await search("tolerances", 1) == [
            {
                "question": "What tolerance should I design for?",
                "answer": "Standard tolerance is ±0.005 inch.",
            }
        ]
    assert (await search("wall thickness"))[0]["question"] == "How thin can walls be?"
    assert (await search("thread sizes"))[0]["answer"] == "Metric M2 through M12."
    (alloy,) = await search("aluminum material")
    assert alloy["answer"] == "Choose 6061 for general-purpose parts."
    for query in ("maximum pocket depth", "overhangs", "enclosed voids"):
        (overview,) = await search(query, 1)
        assert overview["question"] == "What can I make with Zoo Manufacturing?"
    for query in ("quick-turn", "submit", "upload", "PDF", "cost", "submission"):
        assert await search(query) == []
    (request,) = httpx_mock.get_requests()
    assert "authorization" not in request.headers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response", [{"status_code": 503}, {"text": "pages: ["}, {"text": "pages: {}"}]
)
@pytest.mark.parametrize("arguments", [{}, {"query": "tolerance"}])
async def test_guidelines_unavailable_then_retry(
    httpx_mock: HTTPXMock, response: dict, arguments: dict
) -> None:
    httpx_mock.add_response(**response)
    httpx_mock.add_response(text=_FAQ)
    name = "get_manufacturing_guidelines"
    with pytest.raises(ToolError, match="Zoo manufacturing FAQ index is unavailable"):
        await mcp.call_tool(name, arguments=arguments)
    assert ManufacturingDocs._instance is None
    assert ManufacturingDocs not in server._index_tasks

    retry = await mcp.call_tool(name, arguments=arguments)
    assert isinstance(retry, CallToolResult) and retry.structured_content
    assert retry.structured_content["results"]
    assert "message" not in retry.structured_content


@pytest.mark.asyncio
async def test_cancelled_faq_initialization_releases_task() -> None:
    task = server._get_index_task(ManufacturingDocs)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ManufacturingDocs not in server._index_tasks


@pytest.mark.asyncio
async def test_guideline_search_invalid_limit(httpx_mock: HTTPXMock) -> None:
    with pytest.raises(ToolError, match="max_results must be positive"):
        await mcp.call_tool(
            "get_manufacturing_guidelines",
            arguments={"query": "threads", "max_results": 0},
        )
    assert not httpx_mock.get_requests()
