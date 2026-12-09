# SLM for NdFeB Magnets

# NdFeB Magnet Literature Mining & SLM Project

This project collects research papers on sintered **Nd-Fe-B permanent magnets**, extracts their experimental data (composition, processing, and magnetic properties) into a clean database, and fine-tunes a Small Language Model (SLM) to predict magnet properties.

---

## What Has Been Done So Far

### 1. Literature Collection (`fetch_materials_ndfeb.py`)
- Collected **1,033 unique research abstracts** from the OpenAlex API using search terms like *sintered NdFeB coercivity*, *grain boundary diffusion*, *remanence*, and *annealing*.
- Removed duplicate papers and saved the clean list to `ndfeb_openalex.json`.

### 2. Relevant Paper Filtering (`filter_matscibert.py`)
- Used **MatSciBERT** (`m3rg-iitd/matscibert`) to convert each abstract into embeddings and compare it with a standard experimental NdFeB abstract.
- Kept only high-relevance experimental papers (similarity score `>= 0.81`) and removed unrelated papers (like MRI devices or recycling economics), saving the final dataset to `filtered_ndfeb.json`.

---

## Next Steps

### 3. Structured Database Creation *(In Progress)*
- Use a local LLM (`Qwen2.5-3B` via Ollama) to read the filtered abstracts and extract key details: **Composition, Dopants, Processing/Annealing, $H_{cj}$, $B_r$, $(BH)_{\max}$, and $T_c$**.
- Validate the extracted numbers using **Pydantic** and save them into a clean CSV database (`ndfeb_database.csv`).

### 4. Model Training & Fine-Tuning *(Upcoming)*
- Train a baseline **Bi-LSTM** model on the extracted dataset.
- Fine-tune **`Qwen2.5-3B`** using **LoRA** on Google Colab to predict magnetic properties from composition/processing and suggest compositions for target properties.

---

## How to Run

1. **Activate virtual environment & install packages:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
   pip install transformers requests pydantic
