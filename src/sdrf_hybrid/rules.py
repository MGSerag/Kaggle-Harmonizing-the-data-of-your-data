from __future__ import annotations

import re
from collections import defaultdict


def extract_rule_based_candidates(publication_text: str) -> dict[str, list[str]]:
    text = publication_text
    lower_text = publication_text.lower()
    extracted: dict[str, list[str]] = defaultdict(list)

    def add(column_name: str, value: str) -> None:
        clean_value = str(value).strip()
        if not clean_value:
            return
        if clean_value not in extracted[column_name]:
            extracted[column_name].append(clean_value)

    organism_patterns = [
        (r"\b(homo\s+sapiens|human(?:s)?)\b", "Homo sapiens"),
        (r"\b(mus\s+musculus|mouse|mice|murine)\b", "Mus musculus"),
        (r"\b(rattus\s+norvegicus|rat(?:s)?)\b", "Rattus norvegicus"),
        (r"\b(escherichia\s+coli|e\.\s*coli)\b", "Escherichia coli"),
        (r"\b(bos\s+taurus|bovine|cow)\b", "Bos taurus"),
    ]
    for pattern, canonical_value in organism_patterns:
        if re.search(pattern, text, re.I):
            add("Characteristics[Organism]", canonical_value)

    tissue_patterns = [
        (r"\bbrain\b", "brain"),
        (r"\bliver\b", "liver"),
        (r"\blung\b", "lung"),
        (r"\bheart\b", "heart"),
        (r"\bkidney\b", "kidney"),
        (r"\bcolon\b", "colon"),
        (r"\bserum\b", "serum"),
        (r"\bplasma\b", "plasma"),
        (r"\bblood\b", "blood"),
        (r"\bmilk\b", "milk"),
    ]
    for pattern, canonical_value in tissue_patterns:
        if re.search(pattern, lower_text, re.I):
            add("Characteristics[OrganismPart]", canonical_value)

    if re.search(r"\balzheimer", lower_text):
        add("Characteristics[Disease]", "Alzheimer disease")
        add("FactorValue[Disease]", "Alzheimer disease")
    if re.search(r"\bmelanoma\b", lower_text):
        add("Characteristics[Disease]", "melanoma")
        add("FactorValue[Disease]", "melanoma")
    if re.search(r"\bcancer\b|\btumou?r\b", lower_text):
        add("Characteristics[MaterialType]", "tissue")

    if re.search(r"\bfemale\b", lower_text):
        add("Characteristics[Sex]", "female")
    if re.search(r"\bmale\b", lower_text):
        add("Characteristics[Sex]", "male")

    cleavage_patterns = [
        (r"\btrypsin\b", "Trypsin"),
        (r"\blys[-\s]?c\b", "Lys-C"),
        (r"\bglu[-\s]?c\b", "Glu-C"),
        (r"\basp[-\s]?n\b", "Asp-N"),
    ]
    cleavage_hits = [value for pattern, value in cleavage_patterns if re.search(pattern, lower_text)]
    if len(cleavage_hits) >= 2 and "Trypsin" in cleavage_hits and "Lys-C" in cleavage_hits:
        add("Characteristics[CleavageAgent]", "Trypsin|Lys-C")
    else:
        for cleavage_value in cleavage_hits:
            add("Characteristics[CleavageAgent]", cleavage_value)

    if re.search(r"\b(dtt|dithiothreitol)\b", lower_text):
        add("Characteristics[ReductionReagent]", "DTT")
    if re.search(r"\btcep\b", lower_text):
        add("Characteristics[ReductionReagent]", "TCEP")

    if re.search(r"\b(iodoacetamide|iaa)\b", lower_text):
        add("Characteristics[AlkylationReagent]", "Iodoacetamide")
    if re.search(r"\b(chloroacetamide|caa)\b", lower_text):
        add("Characteristics[AlkylationReagent]", "Chloroacetamide")

    label_patterns = [
        (r"\blabel[- ]free\b|\blfq\b", "label free sample"),
        (r"\btmt\s*16\b|\btmt16\b", "TMT16plex"),
        (r"\btmt\s*11\b|\btmt11\b", "TMT11plex"),
        (r"\btmt\s*10\b|\btmt10\b", "TMT10plex"),
        (r"\btmt\s*6\b|\btmt6\b|\btmt\b", "TMT6plex"),
        (r"\bsilac\b", "SILAC"),
        (r"\bitraq\s*8\b|\bitraq8\b", "iTRAQ8plex"),
        (r"\bitraq\s*4\b|\bitraq4\b|\bitraq\b", "iTRAQ4plex"),
    ]
    for pattern, canonical_value in label_patterns:
        if re.search(pattern, lower_text):
            add("Characteristics[Label]", canonical_value)

    fragmentation_patterns = [
        (r"\bethcd\b", "EThcD"),
        (r"\bhcd\b", "HCD"),
        (r"\bcid\b", "CID"),
        (r"\betd\b", "ETD"),
    ]
    for pattern, canonical_value in fragmentation_patterns:
        if re.search(pattern, lower_text):
            add("Comment[FragmentationMethod]", canonical_value)

    fractionation_patterns = [
        (r"\bhigh\s+ph\b|\bbasic\s+rp\b", "high pH RPLC"),
        (r"\bscx\b|strong cation", "SCX"),
        (r"\bsds[- ]page\b", "SDS-PAGE"),
    ]
    for pattern, canonical_value in fractionation_patterns:
        if re.search(pattern, lower_text):
            add("Comment[FractionationMethod]", canonical_value)

    instrument_patterns = [
        (r"\borbitrap astral\b|\bastral\b", "Orbitrap Astral"),
        (r"\borbitrap exploris 480\b|\bexploris 480\b", "Orbitrap Exploris 480"),
        (r"\borbitrap fusion lumos\b", "Orbitrap Fusion Lumos"),
        (r"\borbitrap fusion\b", "Orbitrap Fusion"),
        (r"\bq[- ]exactive hf[- ]x\b", "Q Exactive HF-X"),
        (r"\bq[- ]exactive hf\b", "Q Exactive HF"),
        (r"\bq[- ]exactive plus\b", "Q Exactive Plus"),
        (r"\bq[- ]exactive\b", "Q Exactive"),
        (r"\bltq orbitrap velos\b", "LTQ Orbitrap Velos"),
        (r"\btimstof pro\b", "timsTOF Pro"),
        (r"\btripletof 6600\b|\btriple tof 6600\b", "TripleTOF 6600"),
    ]
    for pattern, canonical_value in instrument_patterns:
        if re.search(pattern, lower_text):
            add("Comment[Instrument]", canonical_value)

    if re.search(r"\bdia\b|data independent", lower_text):
        add("Comment[AcquisitionMethod]", "DIA")
    if re.search(r"\bdda\b|data dependent", lower_text):
        add("Comment[AcquisitionMethod]", "DDA")
    if re.search(r"\blc/ms/ms\b|\blc-ms/ms\b", lower_text):
        add("Comment[AcquisitionMethod]", "LC-MS/MS")

    if re.search(r"\bnano[- ]?lc\b", lower_text):
        add("Comment[Separation]", "nanoLC")
    elif re.search(r"\blc/lc\b", lower_text):
        add("Comment[Separation]", "LC/LC")

    modification_patterns = [
        (r"\boxidation\b", "Oxidation"),
        (r"\bcarbamidomethyl", "Carbamidomethyl"),
        (r"\bphospho(?:rylation)?\b", "Phospho"),
        (r"\bdeamidation\b", "Deamidated"),
        (r"\bacetyl", "Acetyl"),
    ]
    for pattern, canonical_value in modification_patterns:
        if re.search(pattern, lower_text):
            add("Characteristics[Modification]", canonical_value)

    precursor_match = re.search(r"(?:precursor|ms1)[^\n.]{0,80}?(\d+(?:\.\d+)?)\s*(ppm|da)", text, re.I)
    if precursor_match:
        add("Comment[PrecursorMassTolerance]", f"{precursor_match.group(1)} {precursor_match.group(2)}")

    fragment_match = re.search(r"(?:fragment|ms2)[^\n.]{0,80}?(\d+(?:\.\d+)?)\s*(ppm|da|mda)", text, re.I)
    if fragment_match:
        add("Comment[FragmentMassTolerance]", f"{fragment_match.group(1)} {fragment_match.group(2)}")

    gradient_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:min|minute)[^\n.]{0,50}?gradient", text, re.I)
    if gradient_match:
        add("Comment[GradientTime]", f"{gradient_match.group(1)} min")

    return {column: values for column, values in extracted.items() if values}
