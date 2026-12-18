import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

train_df = pd.read_csv("train_244.csv")
test_df = pd.read_csv("gold_test_50.csv")

def make_text(df):
    return (
        df["composition"].fillna("") + " | "
        + df["dopants"].fillna("") + " | "
        + df["processing_method"].fillna("")
    )

for target in ["hcj_kOe", "bhmax_MGOe", "br_T"]:
    tr = train_df.dropna(subset=[target]).copy()
    te = test_df.dropna(subset=[target]).copy()
    if len(te) < 5:
        continue

    tr["text"] = make_text(tr)
    te["text"] = make_text(te)

    pre = ColumnTransformer([
        ("txt", TfidfVectorizer(max_features=150, ngram_range=(1, 2)), "text"),
        ("num", SimpleImputer(strategy="median"), ["annealing_temp_C"]),
    ])

    model = Pipeline([
        ("pre", pre),
        ("reg", RandomForestRegressor(n_estimators=200, random_state=42)),
    ])

    model.fit(tr[["text", "annealing_temp_C"]], tr[target])
    preds = model.predict(te[["text", "annealing_temp_C"]])

    print(
        f"[{target}] train={len(tr)}, test={len(te)} | "
        f"MAE={mean_absolute_error(te[target], preds):.3f} | "
        f"R2={r2_score(te[target], preds):.3f}"
    )
