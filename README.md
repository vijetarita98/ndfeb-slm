# ndfeb-slm

**Literature mining and a small language model (SLM) pipeline for sintered Nd–Fe–B permanent magnets.**

`ndfeb-slm` collects research abstracts, keeps the experimental Nd–Fe–B papers, extracts structured **composition–processing–structure–property (CPSP)** records with physics-based validation, and fine-tunes a 4-bit QLoRA SLM to predict magnetic properties: intrinsic coercivity $H_{cj}$, remanence $B_r$, maximum energy product $(BH)_{\max}$ and Curie temperature $T_c$. The model is benchmarked against simple baselines and a zero-shot base model on a manually verified gold test set. A frontier-LLM comparison is planned.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Status](https://img.shields.io/badge/status-active%20development-orange)
![Model](https://img.shields.io/badge/model-Qwen2.5--3B--Instruct-purple)
![Fine--tuning](https://img.shields.io/badge/fine--tuning-4--bit%20QLoRA-green)

---

## Pipeline overview

```mermaid
flowchart LR
    A[OpenAlex API<br/>1,033 abstracts] --> B[MatSciBERT filter<br/>956 papers ≥ 0.81]
    B --> C[Qwen2.5-3B CPSP extraction<br/>+ Pydantic validation<br/>301 raw rows]
    C --> D[Physics QC + cleaning<br/>294 rows]
    D --> E[Stratified split<br/>244 train / 50 gold]
    E --> F[QLoRA fine-tuning<br/>Qwen2.5-3B, 4-bit NF4]
    E --> G[Baselines<br/>RF · Bi-LSTM · zero-shot]
    F --> H[Evaluation on gold set]
    G --> H
    H -.-> I[Frontier-LLM benchmark<br/>Claude · Gemini · ChatGPT<br/>planned]
```

| Stage | Script(s) / notebook(s) | Output | Status |
|---|---|---|---|
| 1. Literature collection | `fetch_materials_ndfeb.py` | `ndfeb_openalex.json` (1,033 abstracts) | ✅ Done |
| 2. Semantic filtering | `filter_matscibert.py` | `filtered_ndfeb.json` (956 papers) | ✅ Done |
| 3. CPSP extraction | `qwen_local.py`, `extract_cpsp.py` | 301 raw rows | ✅ Done |
| 4. QC, cleaning, EDA, split | `ndfeb_qc.py`, `clean_db.py`, `eda_ndfeb.py`, `split_gold_set.py`, `make_jsonl.py` | `ndfeb_database.csv` (294 rows), train/gold CSV + JSONL, `eda_figures/` | ✅ Done |
| 5. Baselines (Random Forest, Bi-LSTM, zero-shot Qwen2.5-3B-Instruct) | `baseline_tabular.py`, `baseline_bilstm.py`, `notebooks/03_baselines_rf_bilstm_colab.ipynb`, `notebooks/04_eval_zero_shot_colab.ipynb` | Gold-set metrics | ✅ Done |
| 6. QLoRA fine-tuning & evaluation (4-bit NF4) | `notebooks/02_qlora_train_eval_colab.ipynb` | LoRA adapter, gold-set metrics | ✅ Done |
| 7. Frontier-LLM benchmark (Claude, Gemini, ChatGPT) | — | Gold-set metrics | ⏳ Planned |

---

## Method

### 1. Literature collection
- Queried the [OpenAlex API](https://openalex.org/) for *sintered NdFeB coercivity*, *grain boundary diffusion*, *remanence* and *annealing*.
- Rebuilt abstracts from OpenAlex's `abstract_inverted_index` and removed duplicates. This gave **1,033 unique abstracts** (`ndfeb_openalex.json`).

### 2. Semantic filtering
- Embedded each abstract with [`m3rg-iitd/matscibert`](https://huggingface.co/m3rg-iitd/matscibert) (mean pooling) and scored it by cosine similarity against a reference abstract describing an experimental Nd–Fe–B study.
- Kept **956 papers** with similarity ≥ 0.81 (`filtered_ndfeb.json`). About 881 of these are high-relevance candidates (≥ 0.83).

### 3. Structured CPSP extraction
- `Qwen/Qwen2.5-3B-Instruct` (FP16, Google Colab T4), with deterministic decoding (`do_sample=False`) and an automatic retry when the output isn't valid JSON.
- A Pydantic schema enforces physically plausible ranges:

| Field | Unit | Allowed range |
|---|---|---|
| `hcj_kOe` | kOe | 1 – 45 |
| `br_T` | T | 0.4 – 1.65 |
| `bhmax_MGOe` | MGOe | 5 – 60 |
| `tc_C` | °C | 250 – 450 |
| `annealing_temp_C` | °C | 300 – 1150 |

- Extraction produced **301 raw rows** (down to similarity 0.8313), which were cleaned to **294 rows** (`ndfeb_database.csv`).

**Schema:** `doi, year, similarity_score, title, composition, dopants, processing_method, annealing_temp_C, hcj_kOe, br_T, bhmax_MGOe, tc_C`

### 4. Physics-based QC audit, EDA and split
- **Rule-based QC** (`ndfeb_qc.py`). See the findings below.
- **Stratified, leakage-free split** (`split_gold_set.py`, `random_state=42`):
  - Rows are stratified by which properties they report ($H_{cj}$ / $B_r$ / $(BH)_{\max}$ / $T_c$), with a minimum number of gold rows per stratum so that rare properties are represented.
  - Rows sharing a DOI or a normalised title are grouped and kept on the same side of the split. DOI, exact-title and fuzzy-title checks confirm there is no overlap between train and gold.
  - Output: **244 train / 50 gold** (`train_244.csv`, `gold_test_50.csv`). The gold rows are checked by hand against their source abstracts (`gold_test_50_for_review.csv`).
- **Chat-format data** (`make_jsonl.py`): `train_244.jsonl`, `gold_test_50.jsonl`.
- **EDA** (`eda_ndfeb.py`): 7 figures at 300 dpi in `eda_figures/`: property distributions, field coverage, processing routes, dopant frequency, scatter plots, correlation heatmap and papers per year.

### 5. Modelling
- **QLoRA** (`notebooks/02_qlora_train_eval_colab.ipynb`): `Qwen/Qwen2.5-3B-Instruct` in 4-bit NF4, LoRA `r=16`, `alpha=32`, target modules `q_proj, k_proj, v_proj, o_proj`, trained and evaluated on a Colab T4.
- **Baselines** (`notebooks/03_baselines_rf_bilstm_colab.ipynb`, `baseline_tabular.py`, `baseline_bilstm.py`): Random Forest on tabular features and Bi-LSTM on text.
- **Zero-shot** (`notebooks/04_eval_zero_shot_colab.ipynb`): base `Qwen2.5-3B-Instruct` in `fp16` on a Kaggle/Colab T4, with no fine-tuning.
- **Frontier comparison (planned):** Claude, Gemini and ChatGPT on the same 50 gold rows with an identical prompt.

---

## Data QC findings

Range validation alone is not enough. Several systematic errors produce values that fall inside the allowed ranges, so they pass the Pydantic schema. The QC audit flagged:

| Issue | Count | Example / cause |
|---|---|---|
| $4\pi \approx 12.566$ written as a property value | **20** (in `hcj_kOe` or `bhmax_MGOe`) | Unit-conversion artefact from the extractor, not a measured value |
| Materials that are not Nd–Fe–B | **15** | SmCo₅, Sm₂Fe₁₇Nₓ, MnBi, FeSiB soft-magnetic cores, Ni-Mn-Ga |
| Impossible $(BH)_{\max}$ for the reported $B_r$ | **8** | Violates the limit $(BH)_{\max} \le B_r^2/4\mu_0$, i.e. $(BH)_{\max}[\text{MGOe}] \le 25\,B_r[\text{T}]^2$ |
| Wrong temperature field | — | Kelvin values stored as °C (e.g. 773.15); sintering temperatures stored as annealing temperatures |

Per-row flags are written to `eda_figures/eda_flagged_rows.csv`, and the gold rows are reviewed by hand before benchmarking.

---

## Benchmark results (`gold_test_50.jsonl`, n = 50)

Metric: mean absolute error per property, computed over the gold rows that report that property. For the LLMs, the share of outputs that are valid, schema-compliant JSON is also reported.

| Model | Type | $H_{cj}$ MAE (kOe) | $B_r$ MAE (T) | $(BH)_{\max}$ MAE (MGOe) | $T_c$ MAE (°C) | Valid JSON (%) |
|---|---|---|---|---|---|---|
| Random Forest | Tabular baseline | **3.457** (n=24, R²=0.795) | **0.149** (n=13, R²=0.557) | **5.105** (n=22, R²=0.783) | — (n<5) | — |
| Bi-LSTM | Text baseline | 8.041 (n=24, R²=−0.124) | 0.249 (n=13, R²=0.129) | 17.743 (n=22, R²=−1.507) | — (n<5) | — |
| Qwen2.5-3B-Instruct | Zero-shot (`fp16`) | 1164.718 (n=20, R²=−11628.297) | 0.559 (n=9, R²=−4.358) | 214.055 (n=16, R²=−3394.173) | **31.233** (n=6, R²=−17.770) | 78.0% (39/50) |
| Qwen2.5-3B-Instruct + QLoRA | Fine-tuned (4-bit) | 10.430 (n=4, R²=−0.272) | — (n=1) | 12.801 (n=11, R²=−0.453) | — (n=0) | **100%** (50/50) |
| Claude | Frontier API | TBD | TBD | TBD | TBD | TBD |
| Gemini | Frontier API | TBD | TBD | TBD | TBD | TBD |
| ChatGPT | Frontier API | TBD | TBD | TBD | TBD | TBD |

*n = number of gold-set rows scored for that property. MAE is reported only when n ≥ 5; "—" means too few rows. **Bold** = best score in each column so far.*

### Zero-Shot Failure Analysis

Without fine-tuning, base `Qwen2.5-3B-Instruct` produced valid, schema-compliant JSON for only 78.0% of gold rows (39/50). Its numeric predictions suffered severe unit and scale errors, mainly on `hcj_kOe` and `bhmax_MGOe`. The model often answered in SI units (e.g. `kA/m` or `kJ/m³`) instead of the required `kOe` and `MGOe`, which gave MAEs in the hundreds to thousands and heavily negative R² scores (e.g. R² = −11628.297 for $H_{cj}$). This failure mode motivates two design choices in the pipeline:

- **Domain-specific QLoRA fine-tuning**, which teaches the model the target schema and units (100% valid JSON on the gold set after fine-tuning).
- **Pydantic physics-bounds validation**, which catches out-of-range values such as these at extraction time.

---

## Repository structure

```
ndfeb-slm/
├── fetch_materials_ndfeb.py     # 1. OpenAlex collection + abstract reconstruction
├── filter_matscibert.py         # 2. MatSciBERT similarity filtering
├── qwen_local.py                # 3. Qwen2.5 inference wrapper (deterministic, JSON retry)
├── extract_cpsp.py              # 3. CPSP extraction + Pydantic validation
├── ndfeb_qc.py                  # 4. Shared QC rules, normalisation, dopant parsing
├── clean_db.py                  # 4. Cleaning raw extraction → ndfeb_database.csv
├── split_gold_set.py            # 4. Stratified, leakage-free train/gold split
├── make_jsonl.py                # 4. CSV → chat-format JSONL
├── eda_ndfeb.py                 # 4. EDA figures + summary
├── baseline_tabular.py          # 5. Random Forest baseline
├── baseline_bilstm.py           # 5. Bi-LSTM baseline
├── notebooks/
│   ├── 02_qlora_train_eval_colab.ipynb      # 6. 4-bit NF4 QLoRA fine-tuning & eval
│   ├── 03_baselines_rf_bilstm_colab.ipynb   # 5. Random Forest & Bi-LSTM baselines
│   └── 04_eval_zero_shot_colab.ipynb        # 5. Zero-shot Qwen2.5-3B-Instruct eval (fp16, T4)
├── ndfeb_openalex.json          # 1,033 abstracts
├── filtered_ndfeb.json          # 956 filtered papers
├── ndfeb_database.csv           # 294 cleaned CPSP rows
├── train_244.csv / .jsonl       # Training split
├── gold_test_50.csv / .jsonl    # Gold test split
├── gold_test_50_for_review.csv  # Gold rows + source abstracts for manual verification
└── eda_figures/                 # 7 figures (300 dpi), eda_summary.txt, eda_flagged_rows.csv
```

---

## How to run

### Local (Ubuntu, Python venv)

```bash
git clone https://github.com/vijetarita98/ndfeb-slm.git
cd ndfeb-slm

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install requests torch transformers accelerate pydantic pandas numpy scipy \
            scikit-learn matplotlib seaborn

# 1. Collect abstracts from OpenAlex
python fetch_materials_ndfeb.py            # -> ndfeb_openalex.json

# 2. Semantic filtering with MatSciBERT
python filter_matscibert.py                # -> filtered_ndfeb.json

# 3. CPSP extraction (a GPU is recommended; CPU works but is slow)
python extract_cpsp.py                     # -> raw extraction rows

# 4. Cleaning, split, JSONL, EDA
python clean_db.py                         # -> ndfeb_database.csv
python split_gold_set.py --db ndfeb_database.csv --json filtered_ndfeb.json
python make_jsonl.py                       # -> train_244.jsonl, gold_test_50.jsonl
python eda_ndfeb.py --db ndfeb_database.csv --outdir eda_figures

# 5. Baselines
python baseline_tabular.py
python baseline_bilstm.py
```

### Google Colab / Kaggle (T4 GPU)

Fine-tuning and evaluation run from the notebooks in `notebooks/`:

- `02_qlora_train_eval_colab.ipynb`: 4-bit QLoRA fine-tuning and gold-set evaluation
- `03_baselines_rf_bilstm_colab.ipynb`: Random Forest and Bi-LSTM baselines
- `04_eval_zero_shot_colab.ipynb`: zero-shot `Qwen2.5-3B-Instruct` evaluation

For QLoRA fine-tuning:

1. **Runtime → Change runtime type → T4 GPU.**
2. Add your Hugging Face token as a Colab secret named `HF_TOKEN`.
3. Upload `train_244.jsonl` and `gold_test_50.jsonl`.

```python
!pip install -q -U transformers datasets peft bitsandbytes trl accelerate scikit-learn
```

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,   # T4 has no bf16 support
    bnb_4bit_use_double_quant=True,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="auto")
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
))
model.print_trainable_parameters()
```

Then train with `trl.SFTTrainer` on the chat-formatted JSONL files.

> **Note (transformers ≥ 5):** `warmup_ratio` has been removed from `TrainingArguments`/`SFTConfig`. Use `warmup_steps=0.05` instead; a float below 1 is read as a fraction of the total training steps.

> **Zero-shot evaluation:** `04_eval_zero_shot_colab.ipynb` runs in `fp16` on a free T4 GPU. It needs neither `bitsandbytes` nor an `HF_TOKEN` secret, because `Qwen/Qwen2.5-3B-Instruct` is a public model.

---

## Limitations

- Values are extracted from **abstracts only**. Properties reported only in full-text tables or figures are not captured.
- The dataset is **sparse in its targets**: most rows report only one of $H_{cj}$, $B_r$, $(BH)_{\max}$ or $T_c$, so there are few examples that combine several properties. Per-property gold-set sample sizes are small (see *n* in the results table).
- Labels come from a 3B-parameter extractor. The QC flags and the hand-verified gold set limit the error, but they don't remove it from the training split.
- Literature data is biased towards positive results (papers tend to report improved properties).

---

## Roadmap

- [ ] Finish manual verification of all 50 gold rows against their source abstracts
- [ ] Apply the QC flags to the training split (set 4π artefacts to null, remove non-Nd–Fe–B rows, fix temperature fields)
- [x] Finish the Random Forest and Bi-LSTM baselines
- [x] Run the zero-shot Qwen2.5-3B-Instruct baseline
- [x] Train and evaluate the QLoRA adapter; report MAE and the valid-JSON rate
- [ ] Benchmark Claude, Gemini and ChatGPT on the same gold set with an identical prompt
- [ ] Release the cleaned dataset and LoRA adapter on the Hugging Face Hub
- [ ] Extend extraction from abstracts to full-text tables
- [ ] (Optional) Add a CI workflow and a `pytest` suite for the QC and split logic

---

## Acknowledgements

- [OpenAlex](https://openalex.org/), the open scholarly metadata API
- [MatSciBERT](https://huggingface.co/m3rg-iitd/matscibert) (Gupta et al., *npj Computational Materials*, 2022)
- [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) by the Qwen Team
- Hugging Face `transformers`, `peft`, `trl` and `bitsandbytes`

## License

To be added.
