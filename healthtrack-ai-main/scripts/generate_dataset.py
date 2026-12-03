"""Generate the synthetic (mock) symptom dataset used to train the model.

Each condition has a profile: symptom -> probability that a patient with that
condition reports the symptom. Synthetic patients are sampled from those
profiles, plus a small amount of "noise" symptoms, so the classes overlap the
way real presentations do. The data is fictional and for demonstration only.

Usage:
    python scripts/generate_dataset.py            # writes data/symptom_data.csv
    python scripts/generate_dataset.py --rows 400 --seed 7
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

OUTPUT_PATH = Path(__file__).resolve().parents[1] / "data" / "symptom_data.csv"

# condition -> {symptom: probability of reporting it}
CONDITION_PROFILES: dict[str, dict[str, float]] = {
    "Common Cold": {
        "runny nose": 0.9, "sneezing": 0.8, "sore throat": 0.7, "cough": 0.6,
        "congestion": 0.8, "mild fever": 0.25, "fatigue": 0.35, "headache": 0.3,
    },
    "Influenza": {
        "fever": 0.9, "body aches": 0.85, "fatigue": 0.85, "cough": 0.8,
        "headache": 0.7, "chills": 0.7, "sore throat": 0.45, "loss of appetite": 0.5,
    },
    "COVID-19": {
        "fever": 0.7, "cough": 0.8, "fatigue": 0.75, "loss of smell": 0.6,
        "loss of taste": 0.55, "shortness of breath": 0.4, "body aches": 0.5,
        "sore throat": 0.4, "headache": 0.45,
    },
    "Allergic Rhinitis": {
        "sneezing": 0.9, "runny nose": 0.85, "itchy eyes": 0.8, "congestion": 0.6,
        "watery eyes": 0.65, "cough": 0.2,
    },
    "Migraine": {
        "headache": 0.98, "nausea": 0.65, "sensitivity to light": 0.8,
        "blurred vision": 0.4, "vomiting": 0.35, "dizziness": 0.3,
    },
    "Gastroenteritis": {
        "nausea": 0.85, "vomiting": 0.75, "diarrhea": 0.9, "abdominal pain": 0.8,
        "fever": 0.4, "fatigue": 0.5, "loss of appetite": 0.6, "dehydration": 0.4,
    },
    "Urinary Tract Infection": {
        "painful urination": 0.9, "frequent urination": 0.85, "abdominal pain": 0.4,
        "fever": 0.25, "back pain": 0.3, "cloudy urine": 0.5,
    },
    "Asthma": {
        "shortness of breath": 0.9, "wheezing": 0.9, "chest tightness": 0.75,
        "cough": 0.7, "fatigue": 0.3,
    },
    "Bronchitis": {
        "cough": 0.98, "mucus production": 0.8, "fatigue": 0.6, "chest tightness": 0.45,
        "shortness of breath": 0.4, "mild fever": 0.35, "sore throat": 0.3, "wheezing": 0.25,
    },
    "Strep Throat": {
        "sore throat": 0.98, "fever": 0.7, "swollen glands": 0.7,
        "painful swallowing": 0.8, "headache": 0.4, "nausea": 0.2, "rash": 0.1,
    },
    "Hypertension": {
        "headache": 0.45, "dizziness": 0.5, "blurred vision": 0.3, "chest pain": 0.2,
        "shortness of breath": 0.25, "fatigue": 0.35, "nosebleed": 0.1,
    },
    "Type 2 Diabetes": {
        "increased thirst": 0.85, "frequent urination": 0.85, "fatigue": 0.7,
        "blurred vision": 0.5, "slow healing wounds": 0.45, "unexplained weight loss": 0.4,
        "numbness in hands or feet": 0.3,
    },
    "Anemia": {
        "fatigue": 0.95, "pale skin": 0.7, "dizziness": 0.55, "shortness of breath": 0.45,
        "cold hands and feet": 0.5, "headache": 0.35, "chest pain": 0.1,
    },
    "Food Allergy Reaction": {
        "rash": 0.7, "itching": 0.75, "swelling": 0.5, "nausea": 0.45,
        "abdominal pain": 0.4, "vomiting": 0.35, "shortness of breath": 0.2,
    },
    "Dengue Fever": {
        "high fever": 0.95, "severe headache": 0.8, "pain behind eyes": 0.7,
        "joint pain": 0.8, "muscle pain": 0.75, "rash": 0.5, "nausea": 0.5, "fatigue": 0.7,
    },
}

NOISE_PROBABILITY = 0.03  # chance a patient also reports an unrelated symptom


def all_symptoms() -> list[str]:
    """Return the sorted vocabulary of every symptom across all profiles."""
    return sorted({s for profile in CONDITION_PROFILES.values() for s in profile})


def generate_rows(rows_per_condition: int, rng: random.Random) -> list[dict]:
    """Sample synthetic patients. Every patient reports at least one symptom."""
    symptoms = all_symptoms()
    rows: list[dict] = []
    for condition, profile in CONDITION_PROFILES.items():
        for _ in range(rows_per_condition):
            while True:
                reported = {s for s, p in profile.items() if rng.random() < p}
                reported |= {s for s in symptoms if s not in profile and rng.random() < NOISE_PROBABILITY}
                if reported:
                    break
            row = {s: int(s in reported) for s in symptoms}
            row["condition"] = condition
            rows.append(row)
    rng.shuffle(rows)
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = all_symptoms() + ["condition"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=200, help="synthetic patients per condition")
    parser.add_argument("--seed", type=int, default=42, help="random seed for reproducibility")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()

    rows = generate_rows(args.rows, random.Random(args.seed))
    write_csv(rows, args.output)
    print(f"Wrote {len(rows)} rows, {len(all_symptoms())} symptoms, "
          f"{len(CONDITION_PROFILES)} conditions -> {args.output}")


if __name__ == "__main__":
    main()
