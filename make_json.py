import json
import pandas as pd

SYSTEM_PROMPT = (
    "You are a materials-science assistant specializing in sintered Nd-Fe-B permanent magnets. "
    "Given the composition, dopants, processing method, and annealing temperature, "
    "predict the magnetic properties as a strict JSON object."
)

def val_or_null(x):
    if pd.isna(x):
        return None
    return round(float(x), 3)

def csv_to_jsonl(csv_path, jsonl_path):
    df = pd.read_csv(csv_path)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for _, row in df.iterrows():
            user_prompt = (
                "Predict the magnetic properties (hcj_kOe, br_T, bhmax_MGOe, tc_C) for this Nd-Fe-B magnet:\n"
                f"Composition: {row['composition'] if pd.notna(row['composition']) else 'Unknown'}\n"
                f"Dopants: {row['dopants'] if pd.notna(row['dopants']) else 'None'}\n"
                f"Processing Method: {row['processing_method'] if pd.notna(row['processing_method']) else 'Unknown'}\n"
                f"Annealing Temp (C): {row['annealing_temp_C'] if pd.notna(row['annealing_temp_C']) else 'Not specified'}"
            )

            target_json = json.dumps({
                "hcj_kOe": val_or_null(row["hcj_kOe"]),
                "br_T": val_or_null(row["br_T"]),
                "bhmax_MGOe": val_or_null(row["bhmax_MGOe"]),
                "tc_C": val_or_null(row["tc_C"]),
            })

            record = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": target_json},
                ]
            }
            f.write(json.dumps(record) + "\n")

    print(f"Saved {len(df)} records to {jsonl_path}")

# Convert both splits
csv_to_jsonl("train_244.csv", "train_244.jsonl")
csv_to_jsonl("gold_test_50.csv", "gold_test_50.jsonl")
