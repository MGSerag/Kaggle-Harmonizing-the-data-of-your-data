from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from prompt_template import render_stage1_prompt, render_stage2_prompt
from sdrf_hybrid.filename_tokens import parse_filename_tokens
from sdrf_hybrid.gemini_client import GeminiJSONClient, GeminiModelConfig
from sdrf_hybrid.lookup import finalize_candidate_list, first_candidate_or_none, load_lookup_corpus
from sdrf_hybrid.pubtext import chunk_publication_text, find_pubtext_path, load_pubtext_sections, render_publication_text
from sdrf_hybrid.rules import extract_rule_based_candidates
from sdrf_hybrid.schema import (
    SubmissionSchema,
    base_column_name,
    blank_prediction_frame,
    default_placeholder,
    is_row_level_column,
    load_submission_schema,
    should_allow_global_fallback,
)


LOGGER = logging.getLogger("sdrf_hybrid")


@dataclass
class PipelineConfig:
    sample_submission_path: str
    lookup_dir: str = "artifacts/lookup"
    pubtext_dirs: tuple[str, ...] = ("data/TestPubText", "data/TrainingPubText")
    model_config: GeminiModelConfig = GeminiModelConfig()
    use_stage1_llm: bool = True
    use_stage2_llm: bool = True
    use_rules: bool = True
    use_global_fallbacks: bool = True
    max_pxds: int | None = None


def _merge_candidate_maps(*maps: dict[str, list[str]]) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = defaultdict(list)
    for candidate_map in maps:
        for column_name, values in candidate_map.items():
            for value in values:
                if value not in merged[column_name]:
                    merged[column_name].append(value)
    return dict(merged)


def _column_state_priority(state: str) -> int:
    order = {"supported": 2, "unknown": 1, "not_applicable": 0}
    return order.get(state, -1)


def _merge_stage1_outputs(stage_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    merged = {"paper_facts": defaultdict(list), "raw_file_hints": defaultdict(dict), "column_state": {}}
    for stage_output in stage_outputs:
        for column_name, values in stage_output.get("paper_facts", {}).items():
            for value in values:
                if value not in merged["paper_facts"][column_name]:
                    merged["paper_facts"][column_name].append(value)

        for raw_file, column_map in stage_output.get("raw_file_hints", {}).items():
            for column_name, values in column_map.items():
                merged["raw_file_hints"].setdefault(raw_file, {})
                existing_values = merged["raw_file_hints"][raw_file].setdefault(column_name, [])
                for value in values:
                    if value not in existing_values:
                        existing_values.append(value)

        for column_name, state in stage_output.get("column_state", {}).items():
            current_state = merged["column_state"].get(column_name)
            if current_state is None or _column_state_priority(state) > _column_state_priority(current_state):
                merged["column_state"][column_name] = state

    merged["paper_facts"] = dict(merged["paper_facts"])
    merged["raw_file_hints"] = dict(merged["raw_file_hints"])
    return merged


def _build_lookup_candidates_for_pxd(
    pxd: str,
    target_columns: list[str],
    corpus: dict[str, Any],
    enable_global_fallbacks: bool,
) -> dict[str, list[str]]:
    candidates = _merge_candidate_maps(corpus.get("pride_cache", {}).get(pxd, {}))
    if not enable_global_fallbacks:
        return candidates

    fill_rates = corpus.get("column_fill_rates", {})
    column_modes = corpus.get("column_modes", {})
    for column_name in target_columns:
        if column_name in candidates:
            continue
        if not should_allow_global_fallback(column_name):
            continue
        threshold = 0.90 if column_name.startswith("Characteristics[") else 0.80
        if fill_rates.get(column_name, 0.0) < threshold:
            continue
        mode_value = column_modes.get(base_column_name(column_name))
        if mode_value:
            candidates[column_name] = [mode_value]
    return candidates


def _default_policy(target_columns: list[str], stage1_output: dict[str, Any]) -> dict[str, str]:
    policy: dict[str, str] = {}
    for column_name in target_columns:
        column_state = stage1_output.get("column_state", {}).get(column_name)
        policy[column_name] = default_placeholder(
            column_name,
            meaningful_but_unknown=(column_state == "unknown"),
        )
        if column_state == "not_applicable":
            policy[column_name] = "Not Applicable"
    return policy


def _run_stage1(
    client: GeminiJSONClient | None,
    config: PipelineConfig,
    pxd: str,
    publication_text: str,
    target_columns: list[str],
    raw_files: list[str],
    rule_candidates: dict[str, list[str]],
    lookup_candidates: dict[str, list[str]],
) -> dict[str, Any]:
    if not config.use_stage1_llm:
        return {"paper_facts": {}, "raw_file_hints": {}, "column_state": {}}
    if client is None:
        raise RuntimeError("Stage 1 LLM is enabled but no Gemini client is available.")

    stage_outputs: list[dict[str, Any]] = []
    text_chunks = chunk_publication_text(publication_text)
    LOGGER.info("Stage 1 for %s: %s text chunk(s)", pxd, len(text_chunks))
    for chunk_index, chunk_text in enumerate(text_chunks, start=1):
        LOGGER.info("Stage 1 chunk %s/%s for %s", chunk_index, len(text_chunks), pxd)
        prompt = render_stage1_prompt(
            pxd=pxd,
            publication_text=chunk_text,
            target_columns=target_columns,
            raw_files=raw_files,
            rule_candidates=rule_candidates,
            lookup_candidates=lookup_candidates,
        )
        stage_outputs.append(
            client.generate_json(
                prompt=prompt,
                model=config.model_config.stage1_model,
                description=f"stage-1 evidence extraction for {pxd}, chunk {chunk_index}",
            )
        )
    return _merge_stage1_outputs(stage_outputs)


def _run_stage2(
    client: GeminiJSONClient | None,
    config: PipelineConfig,
    pxd: str,
    raw_files: list[str],
    target_columns: list[str],
    stage1_output: dict[str, Any],
    rule_candidates: dict[str, list[str]],
    lookup_candidates: dict[str, list[str]],
    filename_tokens: dict[str, list[str | None]],
    default_policy: dict[str, str],
) -> dict[str, dict[str, str]]:
    if not config.use_stage2_llm:
        return {}
    if client is None:
        raise RuntimeError("Stage 2 LLM is enabled but no Gemini client is available.")

    prompt = render_stage2_prompt(
        pxd=pxd,
        raw_files=raw_files,
        target_columns=target_columns,
        stage1_output=stage1_output,
        rule_candidates=rule_candidates,
        lookup_candidates=lookup_candidates,
        filename_tokens=filename_tokens,
        default_policy=default_policy,
    )
    stage2_output = client.generate_json(
        prompt=prompt,
        model=config.model_config.stage2_model,
        description=f"stage-2 row assignment for {pxd}",
    )
    cleaned: dict[str, dict[str, str]] = {}
    for raw_file in raw_files:
        raw_payload = stage2_output.get(raw_file, {})
        if isinstance(raw_payload, dict):
            cleaned[raw_file] = {column: str(value) for column, value in raw_payload.items()}
        else:
            cleaned[raw_file] = {}
    return cleaned


def _assign_multislot_values(
    row_payload: dict[str, str],
    target_columns: list[str],
    shared_candidates: dict[str, list[str]],
    corpus: dict[str, Any],
    default_policy: dict[str, str],
) -> None:
    grouped_slots: dict[str, list[str]] = defaultdict(list)
    for column_name in target_columns:
        grouped_slots[base_column_name(column_name)].append(column_name)

    for base_name, slot_columns in grouped_slots.items():
        if len(slot_columns) == 1:
            continue
        base_candidates = finalize_candidate_list(base_name, shared_candidates.get(base_name, []), corpus)
        for slot_index, slot_column in enumerate(slot_columns):
            if slot_column in row_payload:
                continue
            if slot_index < len(base_candidates):
                row_payload[slot_column] = base_candidates[slot_index]
            else:
                row_payload[slot_column] = default_policy.get(slot_column, "Not Applicable")


def _build_prediction_for_pxd(
    pxd_df: pd.DataFrame,
    target_columns: list[str],
    stage1_output: dict[str, Any],
    stage2_output: dict[str, dict[str, str]],
    shared_candidates: dict[str, list[str]],
    filename_tokens: dict[str, list[str | None]],
    default_policy: dict[str, str],
    corpus: dict[str, Any],
) -> pd.DataFrame:
    output_df = blank_prediction_frame(pxd_df, target_columns)
    raw_files = pxd_df["Raw Data File"].astype(str).tolist()
    row_positions = {row_index: position for position, row_index in enumerate(output_df.index)}

    for row_index, raw_file in zip(output_df.index, raw_files):
        row_payload = dict(stage2_output.get(raw_file, {}))
        file_hints = stage1_output.get("raw_file_hints", {}).get(raw_file, {})
        for column_name, values in file_hints.items():
            if column_name not in row_payload and values:
                row_payload[column_name] = values[0]

        for column_name, per_row_values in filename_tokens.items():
            file_value = per_row_values[row_positions[row_index]]
            if file_value and column_name not in row_payload:
                row_payload[column_name] = str(file_value)

        _assign_multislot_values(row_payload, target_columns, shared_candidates, corpus, default_policy)

        for column_name in target_columns:
            if column_name in row_payload:
                finalized_value = first_candidate_or_none(column_name, [[row_payload[column_name]]], corpus)
                if finalized_value:
                    output_df.at[row_index, column_name] = finalized_value
                    continue

            if is_row_level_column(column_name):
                file_value = filename_tokens.get(column_name, [None] * len(raw_files))[row_positions[row_index]]
                if file_value:
                    finalized_value = first_candidate_or_none(column_name, [[str(file_value)]], corpus)
                    if finalized_value:
                        output_df.at[row_index, column_name] = finalized_value
                        continue

            shared_value = first_candidate_or_none(
                column_name,
                [
                    shared_candidates.get(column_name, []),
                    shared_candidates.get(base_column_name(column_name), []),
                ],
                corpus,
            )
            output_df.at[row_index, column_name] = shared_value or default_policy[column_name]

    return output_df


def _build_shared_candidates(
    rule_candidates: dict[str, list[str]],
    lookup_candidates: dict[str, list[str]],
    stage1_output: dict[str, Any],
) -> dict[str, list[str]]:
    return _merge_candidate_maps(
        rule_candidates,
        lookup_candidates,
        stage1_output.get("paper_facts", {}),
    )


def run_pipeline(
    template_df: pd.DataFrame,
    config: PipelineConfig,
    client: GeminiJSONClient | None = None,
) -> pd.DataFrame:
    schema: SubmissionSchema = load_submission_schema(config.sample_submission_path)
    target_columns = schema.target_columns
    corpus = load_lookup_corpus(config.lookup_dir)
    llm_required = config.use_stage1_llm or config.use_stage2_llm
    active_client = client if client is not None else (GeminiJSONClient() if llm_required else None)

    result_frames: list[pd.DataFrame] = []
    grouped_pxds = list(template_df.groupby("PXD"))
    if config.max_pxds is not None:
        grouped_pxds = grouped_pxds[: config.max_pxds]

    for position, (pxd, pxd_df) in enumerate(grouped_pxds, start=1):
        LOGGER.info("[%s/%s] Processing %s", position, len(grouped_pxds), pxd)
        pubtext_path = find_pubtext_path(pxd, list(config.pubtext_dirs))
        if pubtext_path is None:
            raise FileNotFoundError(f"PubText file not found for {pxd}.")

        sections = load_pubtext_sections(pubtext_path)
        publication_text = render_publication_text(sections)
        raw_files = pxd_df["Raw Data File"].astype(str).tolist()

        rule_candidates = extract_rule_based_candidates(publication_text) if config.use_rules else {}
        lookup_candidates = _build_lookup_candidates_for_pxd(
            pxd=pxd,
            target_columns=target_columns,
            corpus=corpus,
            enable_global_fallbacks=config.use_global_fallbacks,
        )
        filename_tokens = parse_filename_tokens(raw_files)

        stage1_output = _run_stage1(
            client=active_client,
            config=config,
            pxd=pxd,
            publication_text=publication_text,
            target_columns=target_columns,
            raw_files=raw_files,
            rule_candidates=rule_candidates,
            lookup_candidates=lookup_candidates,
        )
        default_policy = _default_policy(target_columns, stage1_output)
        stage2_output = _run_stage2(
            client=active_client,
            config=config,
            pxd=pxd,
            raw_files=raw_files,
            target_columns=target_columns,
            stage1_output=stage1_output,
            rule_candidates=rule_candidates,
            lookup_candidates=lookup_candidates,
            filename_tokens=filename_tokens,
            default_policy=default_policy,
        )
        shared_candidates = _build_shared_candidates(rule_candidates, lookup_candidates, stage1_output)
        result_frames.append(
            _build_prediction_for_pxd(
                pxd_df=pxd_df,
                target_columns=target_columns,
                stage1_output=stage1_output,
                stage2_output=stage2_output,
                shared_candidates=shared_candidates,
                filename_tokens=filename_tokens,
                default_policy=default_policy,
                corpus=corpus,
            )
        )

    return pd.concat(result_frames, ignore_index=True) if result_frames else template_df.head(0).copy()
