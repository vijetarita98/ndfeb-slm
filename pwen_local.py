import json
import os
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("QWEN_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
MAX_NEW_TOKENS = 250
MAX_INPUT_TOKENS = 1536

torch.set_num_threads(os.cpu_count() or 4)

SYSTEM_PROMPT = (
    "You are a materials-science information extraction assistant. "
    "Return ONLY one valid JSON object. No markdown, no explanations. "
    "Use null for any value not stated in the abstract. Do not invent numbers."
)

USER_PROMPT_TEMPLATE = """Extract experimental Nd-Fe-B magnet data from the abstract below into strict JSON format.
Rules:
- Convert units if needed: 1 T = 10 kOe; 1000 kA/m = 12.566 kOe; 1 kG = 0.1 T; 1 kJ/m3 = 0.12566 MGOe; Kelvin to Celsius (K - 273.15).
- If multiple samples are reported, extract the sample with the HIGHEST coercivity (Hcj) or best overall performance.
- If a value is not explicitly mentioned, use null. Do NOT guess.

Return JSON with ONLY these exact keys:
{{
  "composition": string or null,
  "dopants": string or null,
  "processing_method": string or null,
  "annealing_temp_C": float or null,
  "hcj_kOe": float or null,
  "br_T": float or null,
  "bhmax_MGOe": float or null,
  "tc_C": float or null
}}

Title: {title}
Abstract: {abstract}
"""

_tokenizer = None
_model = None

def _load():
    global _tokenizer, _model
    if _model is None:
        print(f"Loading {MODEL_ID} on CPU (first call only)...")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        )
        _model.eval()
    return _tokenizer, _model

def _parse_json(text):
    text = re.sub(r"```(?:json)?", "", text).strip()
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object found")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj

@torch.inference_mode()
def _generate(messages):
    tok, model = _load()
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS)
    out = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        repetition_penalty=1.05,
        pad_token_id=tok.eos_token_id,
    )
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True)

def call_qwen(title, abstract, retries=1):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_PROMPT_TEMPLATE.format(
            title=title or "", abstract=abstract or "")},
    ]
    raw = ""
    for _ in range(retries + 1):
        try:
            raw = _generate(messages)
            return _parse_json(raw)
        except Exception as e:
            err = str(e)
            messages = messages[:2] + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "That was not valid JSON. Return only the corrected JSON object."},
            ]
    return None

