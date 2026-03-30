from __future__ import annotations

import re
from typing import Iterable


def _format_label_token(filename: str) -> str | None:
    upper_name = filename.upper()
    if "TMT" in upper_name:
        match = re.search(r"TMT(\d+)", upper_name)
        plex = match.group(1) if match else "6"
        return f"TMT{plex}plex"
    if re.search(r"SILAC|HEAVY|LIGHT|_H_|_L_", upper_name):
        return "SILAC"
    if re.search(r"LFQ|LABELFREE|LABEL[-_ ]FREE|_LF\d|_LF_|LFQ_", upper_name):
        return "label free sample"
    return None


def parse_filename_tokens(raw_files: Iterable[str]) -> dict[str, list[str | None]]:
    raw_file_list = [str(raw_file) for raw_file in raw_files]
    size = len(raw_file_list)
    results: dict[str, list[str | None]] = {
        "Comment[FractionIdentifier]": [None] * size,
        "FactorValue[FractionIdentifier]": [None] * size,
        "Characteristics[BiologicalReplicate]": [None] * size,
        "Characteristics[Label]": [None] * size,
    }

    for index, raw_file in enumerate(raw_file_list):
        fraction_match = re.search(r"(?:_f|_fr|_frac(?:tion)?|_vial)(?:[_\s-]?)(\d+)", raw_file, re.I)
        if fraction_match:
            fraction_value = fraction_match.group(1)
            results["Comment[FractionIdentifier]"][index] = fraction_value
            results["FactorValue[FractionIdentifier]"][index] = fraction_value

        bio_match = re.search(r"(?:_rep|_br|_biol?rep|_biorep|[_-]r)(\d+)", raw_file, re.I)
        if bio_match:
            results["Characteristics[BiologicalReplicate]"][index] = bio_match.group(1)

        fallback_bio_match = re.search(r"(?:^|[_-])(\d+)(?:\.raw|\.mzml)$", raw_file, re.I)
        if not results["Characteristics[BiologicalReplicate]"][index] and fallback_bio_match:
            results["Characteristics[BiologicalReplicate]"][index] = fallback_bio_match.group(1)

        label_value = _format_label_token(raw_file)
        if label_value:
            results["Characteristics[Label]"][index] = label_value

    return results
