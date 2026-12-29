"""Separate Factory catalog requests from public CNC design guidance."""

import asyncio
import re
from dataclasses import dataclass, field
from typing import ClassVar

import httpx
import yaml
from markdown_it import MarkdownIt

from zoo_mcp import ctx, logger
from zoo_mcp.utils.data_retrieval_utils import ZOO_BASE_URL, fetch_url, lookup_tokens

_SOURCE = f"{ZOO_BASE_URL}/manufacturing#faq"
_STOP_WORDS = lookup_tokens("a an the what is are for can how do i my you to of")
_CATALOG_QUALIFIERS = lookup_tokens(
    "and or which available availability choose offer list current currently "
    "zoo factory manufacturing cnc surface"
)
_OVERVIEW = "General Overview"
_CATEGORIES = {
    _OVERVIEW,
    "Capabilities and Limitations",
    "Holes and Threads",
    "Materials and Finishes",
}
_SUBMISSION = re.compile(
    r"\b(submit\w*|submission\w*|quotes?|upcharge|orders?)\b", re.IGNORECASE
)


@dataclass
class ManufacturingDocs:
    """Public CNC design answers, populated on the first guidelines request."""

    answers: dict[str, str] = field(default_factory=dict)
    _instance: ClassVar["ManufacturingDocs | None"] = None
    _init_lock: ClassVar[asyncio.Lock | None] = None

    @classmethod
    def get(cls) -> "ManufacturingDocs":
        """Get the current index, or an empty one before initialization."""
        return cls._instance if cls._instance is not None else cls()

    @classmethod
    async def initialize(cls) -> None:
        """Cache only successful fetches so the next request can retry."""
        if cls._instance is not None:
            return
        if cls._init_lock is None:
            cls._init_lock = asyncio.Lock()
        async with cls._init_lock:
            if cls._instance is not None:
                return
            async with httpx.AsyncClient(verify=ctx, timeout=10) as client:
                text = await fetch_url(
                    client, f"{ZOO_BASE_URL}/faqs.yaml", "Zoo manufacturing FAQ"
                )
            if text:
                try:
                    answers = await asyncio.to_thread(_parse_faq, text)
                except (yaml.YAMLError, KeyError, TypeError):
                    logger.warning("Unexpected Zoo manufacturing FAQ format")
                    return
                if answers:
                    cls._instance = cls(answers)


def _extract_overview_guidance(answer: str) -> str:
    """Keep the machining bullets in the mixed "Before you submit" checklist."""
    lines = answer.splitlines()
    bullets = []
    for token in MarkdownIt().parse(answer):
        if token.type != "list_item_open" or token.level != 1 or not token.map:
            continue
        start, end = token.map
        bullet = "\n".join(lines[start:end]).strip()
        if _SUBMISSION.search(bullet) or re.search(
            r"\b(upload\w*|attach\w*|files?|pdfs?)\b", bullet, re.IGNORECASE
        ):
            continue
        bullets.append(bullet)
    return "\n\n".join(bullets)


def _parse_faq(text: str) -> dict[str, str]:
    """Read the same question and Markdown answer pairs as the website."""
    categories = yaml.safe_load(text)["pages"]["manufacturing"]
    answers = {}
    for category in categories:
        name = category["category"]
        if name not in _CATEGORIES:
            continue
        for entry in category["questions"]:
            question, answer = entry["question"], entry["answer"]
            if not isinstance(question, str) or not isinstance(answer, str):
                continue
            if (
                "delivery time" in question.lower()
                or "supply my own" in question.lower()
                or catalog_topics(question)
            ):
                continue
            if name == _OVERVIEW:
                if guidance := _extract_overview_guidance(answer):
                    answers[question] = guidance
                continue
            # A few design answers end with instructions unrelated to machining.
            sentences = []
            for sentence in re.split(r"(?<=[.!?])(?=\s)", answer):
                if _SUBMISSION.search(sentence):
                    break
                sentences.append(sentence)
            if guidance := "".join(sentences).strip():
                answers[question] = guidance
    return answers


def _keywords(text: str) -> set[str]:
    """Match common singular and plural terms like tolerance(s) and finish(es)."""
    return {
        re.sub(r"(?<=sh)es$|(?<=ss)es$|(?<!s)s$", "", word)
        for word in lookup_tokens(text) - _STOP_WORDS
    }


def catalog_topics(query: str) -> set[str]:
    """Recognize catalog-only questions and leave design searches in the FAQ."""
    topics = _keywords(query) - _CATALOG_QUALIFIERS
    return topics if topics <= {"material", "finish"} else set()


def lookup_guidelines(
    query: str = "", max_results: int | None = None
) -> dict[str, object]:
    """List design answers in FAQ order or rank them by keyword coverage."""
    tokens = _keywords(query)
    if query.strip() and not tokens:
        return {
            "source": _SOURCE,
            "results": [],
            "message": "Provide a machining topic or material.",
        }

    entries = list(ManufacturingDocs.get().answers.items())
    if tokens:
        ranked = []
        for question, answer in entries:
            title_hits = tokens & _keywords(question)
            hits = title_hits | (tokens & _keywords(answer))
            if hits:
                ranked.append(((len(hits), len(title_hits)), question, answer))
        ranked.sort(key=lambda entry: entry[0], reverse=True)
        entries = [(question, answer) for _, question, answer in ranked]
        if max_results is None:
            max_results = 3

    if not entries:
        return {
            "source": _SOURCE,
            "results": [],
            "message": "No matching CNC guidelines. Try fewer keywords.",
        }
    return {
        "source": _SOURCE,
        "results": [
            {"question": question, "answer": answer}
            for question, answer in entries[:max_results]
        ],
    }
