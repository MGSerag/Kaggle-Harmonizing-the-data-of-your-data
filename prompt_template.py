from __future__ import annotations

import json


def render_stage1_prompt(
    pxd: str,
    publication_text: str,
    target_columns: list[str],
    raw_files: list[str],
    rule_candidates: dict[str, list[str]],
    lookup_candidates: dict[str, list[str]],
) -> str:
    return f"""
You are a proteomics metadata evidence miner.

Project:
- PXD: {pxd}
- Raw files: {json.dumps(raw_files, ensure_ascii=True)}

Goal:
- Read the paper text and extract only grounded experiment facts that can support SDRF fields.
- Prefer canonical short strings instead of prose.
- Do not invent values.
- If evidence is ambiguous, keep the value out.

Target SDRF columns:
{json.dumps(target_columns, ensure_ascii=True, indent=2)}

Rule-based candidate hints:
{json.dumps(rule_candidates, ensure_ascii=True, indent=2)}

Lookup candidate hints:
{json.dumps(lookup_candidates, ensure_ascii=True, indent=2)}

Return ONLY valid JSON with this structure:
{{
  "paper_facts": {{
    "COLUMN_NAME": ["value1", "value2"]
  }},
  "raw_file_hints": {{
    "raw_file_name.raw": {{
      "COLUMN_NAME": ["value1"]
    }}
  }},
  "column_state": {{
    "COLUMN_NAME": "supported|unknown|not_applicable"
  }}
}}

Rules:
- Use exact column names from the target list.
- Use arrays for values, even when there is one value.
- Put only evidence-backed values in "paper_facts".
- Use "raw_file_hints" only when the paper or filename evidence clearly differs by file.
- Mark a column "not_applicable" when the field does not make sense for this experiment.
- Mark a column "unknown" when the field could matter but is not stated.

Paper text:
{publication_text}
""".strip()


def render_stage2_prompt(
    pxd: str,
    raw_files: list[str],
    target_columns: list[str],
    stage1_output: dict,
    rule_candidates: dict[str, list[str]],
    lookup_candidates: dict[str, list[str]],
    filename_tokens: dict[str, list[str | None]],
    default_policy: dict[str, str],
) -> str:
    return f"""
You are a proteomics SDRF row builder.

Project:
- PXD: {pxd}
- Raw files: {json.dumps(raw_files, ensure_ascii=True)}

Goal:
- Build final SDRF-ready values for each raw file.
- Output canonical short values only.
- Avoid near-duplicate synonyms for the same field.
- Prefer one canonical value per PXD and column unless row variation is clearly required.

Target SDRF columns:
{json.dumps(target_columns, ensure_ascii=True, indent=2)}

Stage 1 evidence:
{json.dumps(stage1_output, ensure_ascii=True, indent=2)}

Rule-based candidates:
{json.dumps(rule_candidates, ensure_ascii=True, indent=2)}

Lookup candidates:
{json.dumps(lookup_candidates, ensure_ascii=True, indent=2)}

Filename token hints:
{json.dumps(filename_tokens, ensure_ascii=True, indent=2)}

Column default placeholders:
{json.dumps(default_policy, ensure_ascii=True, indent=2)}

Return ONLY valid JSON with this structure:
{{
  "raw_file_name.raw": {{
    "COLUMN_NAME": "single canonical value"
  }}
}}

Rules:
- Use exact raw file names as top-level keys.
- Use exact column names from the target list.
- Use "Not Applicable" when the field is irrelevant.
- Use "not available" only when the field is meaningful but unknown.
- Do not include explanations.
- Do not emit free-form sentences.
- Keep values consistent across files unless filename hints or evidence show real row differences.
""".strip()
