from __future__ import annotations

import json
from pathlib import Path


SECTION_ORDER = ("TITLE", "ABSTRACT", "INTRO", "METHODS", "RESULTS", "FIG", "DISCUSS")


def find_pubtext_path(pxd: str, candidate_directories: list[str | Path]) -> Path | None:
    for directory in candidate_directories:
        path = Path(directory) / f"{pxd}_PubText.json"
        if path.exists():
            return path
    return None


def load_pubtext_sections(pubtext_path: str | Path) -> dict[str, str]:
    with open(pubtext_path, "r", encoding="utf-8", errors="ignore") as handle:
        payload = json.load(handle)
    return {key: str(value) for key, value in payload.items() if isinstance(value, str) and value.strip()}


def render_publication_text(sections: dict[str, str], section_order: tuple[str, ...] = SECTION_ORDER) -> str:
    ordered_blocks: list[str] = []
    for section_name in section_order:
        value = sections.get(section_name)
        if value:
            ordered_blocks.append(f"--- {section_name} ---\n{value}")
    for section_name, value in sections.items():
        if section_name not in section_order and value:
            ordered_blocks.append(f"--- {section_name} ---\n{value}")
    return "\n\n".join(ordered_blocks)


def chunk_publication_text(text: str, max_chars: int = 24000, overlap_chars: int = 1500) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    cursor = 0
    while cursor < len(text):
        end = min(cursor + max_chars, len(text))
        if end < len(text):
            split_point = text.rfind("\n", cursor, end)
            if split_point > cursor:
                end = split_point
        chunk = text[cursor:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        cursor = max(end - overlap_chars, cursor + 1)
    return chunks
