from __future__ import annotations

import difflib
import json
from pathlib import Path
from typing import Any

from sdrf_hybrid.schema import base_column_name


DEFAULT_ONTOLOGY_ALIASES: dict[str, dict[str, str]] = {
    "Characteristics[Organism]": {
        "human": "Homo sapiens",
        "homo sapiens": "Homo sapiens",
        "mouse": "Mus musculus",
        "mice": "Mus musculus",
        "mus musculus": "Mus musculus",
        "rat": "Rattus norvegicus",
        "e. coli": "Escherichia coli",
        "escherichia coli": "Escherichia coli",
        "bovine": "Bos taurus",
        "bos taurus": "Bos taurus",
    },
    "Characteristics[Label]": {
        "label free": "label free sample",
        "label-free": "label free sample",
        "label free sample": "label free sample",
        "lfq": "label free sample",
        "tmt": "TMT6plex",
        "silac": "SILAC",
    },
    "Characteristics[CleavageAgent]": {
        "trypsin": "Trypsin",
        "lys-c": "Lys-C",
        "lysc": "Lys-C",
        "trypsin/lys-c": "Trypsin|Lys-C",
        "trypsin and lys-c": "Trypsin|Lys-C",
        "glu-c": "Glu-C",
        "asp-n": "Asp-N",
    },
    "Comment[FragmentationMethod]": {
        "hcd": "HCD",
        "cid": "CID",
        "etd": "ETD",
        "ethcd": "EThcD",
    },
    "Comment[FractionationMethod]": {
        "high ph rplc": "high pH RPLC",
        "high ph rp": "high pH RPLC",
        "scx": "SCX",
        "sds-page": "SDS-PAGE",
    },
    "Characteristics[ReductionReagent]": {
        "dtt": "DTT",
        "tcep": "TCEP",
    },
    "Characteristics[AlkylationReagent]": {
        "iaa": "Iodoacetamide",
        "iodoacetamide": "Iodoacetamide",
        "caa": "Chloroacetamide",
        "chloroacetamide": "Chloroacetamide",
    },
    "Comment[Separation]": {
        "nanolc": "nanoLC",
        "nano lc": "nanoLC",
        "rplc": "Reversed-Phase",
        "lc/lc": "LC/LC",
        "lc-ms/ms": "LC-MS/MS",
    },
}


def load_lookup_corpus(lookup_dir: str | Path) -> dict[str, Any]:
    lookup_path = Path(lookup_dir)
    corpus: dict[str, Any] = {
        "column_vocab": {},
        "column_modes": {},
        "per_pxd_gold": {},
        "filename_patterns": {},
        "ontology_aliases": DEFAULT_ONTOLOGY_ALIASES,
        "pride_cache": {},
        "column_fill_rates": {},
        "co_occurrence": {},
    }
    if not lookup_path.exists():
        return corpus

    for artifact_name in corpus:
        artifact_path = lookup_path / f"{artifact_name}.json"
        if artifact_path.exists():
            with open(artifact_path, "r", encoding="utf-8") as handle:
                corpus[artifact_name] = json.load(handle)

    if "ontology_aliases" not in corpus or not corpus["ontology_aliases"]:
        corpus["ontology_aliases"] = DEFAULT_ONTOLOGY_ALIASES
    else:
        merged_aliases = {**DEFAULT_ONTOLOGY_ALIASES}
        merged_aliases.update(corpus["ontology_aliases"])
        corpus["ontology_aliases"] = merged_aliases
    return corpus


def save_lookup_corpus(lookup_dir: str | Path, corpus: dict[str, Any]) -> None:
    lookup_path = Path(lookup_dir)
    lookup_path.mkdir(parents=True, exist_ok=True)
    for artifact_name, payload in corpus.items():
        artifact_path = lookup_path / f"{artifact_name}.json"
        with open(artifact_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=True, sort_keys=True)


def normalize_whitespace(value: str) -> str:
    return " ".join(str(value).split()).strip()


def canonicalize_value(column_name: str, value: str, corpus: dict[str, Any]) -> str:
    if value is None:
        return value

    normalized_value = normalize_whitespace(value)
    if not normalized_value:
        return normalized_value

    aliases = corpus.get("ontology_aliases", {}).get(base_column_name(column_name), {})
    alias_key = normalized_value.casefold()
    if alias_key in aliases:
        return aliases[alias_key]
    return normalized_value


def snap_to_training_value(
    column_name: str,
    value: str,
    corpus: dict[str, Any],
    cutoff: float = 0.82,
) -> str:
    base_name = base_column_name(column_name)
    vocabulary = corpus.get("column_vocab", {}).get(base_name, {})
    if not vocabulary:
        return value

    if isinstance(vocabulary, dict):
        candidates = list(vocabulary.keys())
    else:
        candidates = list(vocabulary)

    matches = difflib.get_close_matches(value, candidates, n=1, cutoff=cutoff)
    return matches[0] if matches else value


def finalize_candidate_list(
    column_name: str,
    values: list[str],
    corpus: dict[str, Any],
    snap_cutoff: float = 0.82,
) -> list[str]:
    finalized: list[str] = []
    for value in values:
        if value is None:
            continue
        canonical_value = canonicalize_value(column_name, value, corpus)
        snapped_value = snap_to_training_value(column_name, canonical_value, corpus, cutoff=snap_cutoff)
        if snapped_value not in finalized:
            finalized.append(snapped_value)
    return finalized


def first_candidate_or_none(
    column_name: str,
    candidate_sources: list[list[str]],
    corpus: dict[str, Any],
) -> str | None:
    merged: list[str] = []
    for source_values in candidate_sources:
        for value in source_values:
            if value not in merged:
                merged.append(value)
    finalized = finalize_candidate_list(column_name, merged, corpus)
    return finalized[0] if finalized else None
