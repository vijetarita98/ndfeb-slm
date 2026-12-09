import json
import csv
import os
import re
import time
import requests
from typing import Optional, List
from pydantic import BaseModel, Field, field_validator

# 1. Pydantic Schema with Physical Bounds Validation for NdFeB Magnets
class NdFeBRecord(BaseModel):
    composition: Optional[str] = Field(None, description="Chemical formula, e.g., Nd13.5Dy1.5Fe78B7")
    dopants: Optional[str] = Field(None, description="Diffused or doped elements/compounds, e.g., TbH2, DyF3, Ga, Cu")
    processing_method: Optional[str] = Field(None, description="e.g., Sintering, Grain Boundary Diffusion (GBD), Melt-spinning")
    annealing_temp_C: Optional[float] = Field(None, description="Annealing or diffusion temperature in Celsius")
    hcj_kOe: Optional[float] = Field(None, description="Intrinsic coercivity Hcj in kOe")
    br_T: Optional[float] = Field(None, description="Remanence Br in Tesla (T)")
    bhmax_MGOe: Optional[float] = Field(None, description="Maximum energy product (BH)max in MGOe")
    tc_C: Optional[float] = Field(None, description="Curie temperature Tc in Celsius")

    @field_validator("hcj_kOe")
    @classmethod
    def validate_hcj(cls, v):
        if v is not None and not (1.0 <= v <= 45.0):
            return None  # Out of realistic NdFeB range
        return v

    @field_validator("br_T")
    @classmethod
    def validate_br(cls, v):
        if v is not None and not (0.4 <= v <= 1.65):
            return None
        return v

    @field_validator("bhmax_MGOe")
    @classmethod
    def validate_bhmax(cls, v):
        if v is not None and not (5.0 <= v <= 60.0):
            return None
        return v

    @field_validator("tc_C")
    @classmethod
    def validate_tc(cls, v):
        if v is not None and not (250.0 <= v <= 450.0):
            return None
        return v

    @field_validator("annealing_temp_C")
    @classmethod
    def validate_temp(cls, v):
        if v is not None and not (300.0 <= v <= 1150.0):
            return None
        return v


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"
INPUT_FILE = "filtered_ndfeb.json"
OUTPUT_CSV = "ndfeb_database.csv"
SCORE_CUTOFF = 0.83  # Purest experimental papers filter

CSV_COLUMNS = [
    "doi", "year", "similarity_score", "title",
    "composition", "dopants", "processing_method", "annealing_temp_C",
    "hcj_kOe", "br_T", "bhmax_MGOe", "tc_C"
]

PROMPT_TEMPLATE = """You are a materials science data extractor. Extract experimental Nd-Fe-B magnet data from the abstract below into strict JSON format.
Rules:
- Convert units if needed: 1 T = 10 kOe; 1000 kA/m = 12.566 kOe; 1 kG = 0.1 T; 1 kJ/m3 = 0.12566 MGOe; Kelvin to Celsius (K - 273.15).
- If multiple samples are reported, extract the sample with the HIGHEST coercivity (Hcj) or best overall performance.
- If a value is not explicitly mentioned, use null. Do NOT guess.
- Return ONLY valid JSON with these exact keys:
{{"composition": string or null, "dopants": string or null, "processing_method": string or null, "annealing_temp_C": float or null, "hcj_kOe": float or null, "br_T": float or null, "bhmax_MGOe": float or null, "tc_C": float or null}}

Title: {title}
Abstract: {abstract}
JSON:"""


def call_qwen(title: str, abstract: str) -> Optional[dict]:
    prompt = PROMPT_TEMPLATE.format(title=title, abstract=abstract)
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 250}
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=90)
        resp.raise_for_status()
        raw_text = resp.json().get("response", "").strip()
        match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not match:
            return None
        return json.loads(match.group(0))
    except Exception as e:
        print(f"  [Warning] LLM/Parse error: {e}")
        return None


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        papers = json.load(f)

    # Filter >= 0.83 to skip circular economy / non-experimental noise
    target_papers = [p for p in papers if p.get("similarity_score", 0) >= SCORE_CUTOFF]
    print(f"Loaded {len(papers)} filtered papers -> Processing {len(target_papers)} papers (score >= {SCORE_CUTOFF})")

    # Load already processed titles for resume/checkpointing
    processed_titles = set()
    file_exists = os.path.exists(OUTPUT_CSV)
    if file_exists:
        with open(OUTPUT_CSV, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                processed_titles.add(row["title"].strip().lower())
        print(f"Resuming: {len(processed_titles)} papers already saved in {OUTPUT_CSV}")

    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()

        valid_rows_added = 0
        start_time = time.time()

        for idx, paper in enumerate(target_papers, 1):
            title = (paper.get("title") or "").strip()
            if title.lower() in processed_titles:
                continue

            raw_data = call_qwen(title, paper.get("abstract", ""))
            if raw_data is None:
                continue

            try:
                record = NdFeBRecord(**raw_data)
            except Exception:
                continue

            # Keep row if at least one magnetic property was extracted
            has_property = any([
                record.hcj_kOe is not None,
                record.br_T is not None,
                record.bhmax_MGOe is not None,
                record.tc_C is not None
            ])

            row_data = {
                "doi": paper.get("doi"),
                "year": paper.get("year"),
                "similarity_score": paper.get("similarity_score"),
                "title": title,
                "composition": record.composition,
                "dopants": record.dopants,
                "processing_method": record.processing_method,
                "annealing_temp_C": record.annealing_temp_C,
                "hcj_kOe": record.hcj_kOe,
                "br_T": record.br_T,
                "bhmax_MGOe": record.bhmax_MGOe,
                "tc_C": record.tc_C,
            }

            if has_property:
                writer.writerow(row_data)
                f.flush()  # Immediate disk save (checkpoint)
                valid_rows_added += 1

            if idx % 20 == 0 or idx == len(target_papers):
                elapsed = (time.time() - start_time) / 60
                print(f"[{idx}/{len(target_papers)}] Valid rows saved: {valid_rows_added} | Elapsed: {elapsed:.1f} min")

    print(f"\nDONE! Total valid experimental rows saved to {OUTPUT_CSV}: {valid_rows_added}")


if __name__ == "__main__":
    main()
