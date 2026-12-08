import time
import json
import ollama

sample_abstract = (
    "Sintered Nd13.5Dy1.5Fe78B7 permanent magnets were prepared by grain boundary diffusion "
    "using TbF3 powders and annealed at 500 C for 2 h. The diffused magnet exhibited an "
    "intrinsic coercivity Hcj of 22.4 kOe, remanence Br of 1.31 T, maximum energy product "
    "(BH)max of 41.8 MGOe, and Curie temperature Tc of 315 C."
)

prompt = f"""Extract NdFeB magnet data from the text into a valid JSON object with these exact keys:
- composition (string)
- dopants (list of strings)
- processing_method (string)
- annealing_temp_C (number or null)
- Hcj_kOe (number or null)
- Br_T (number or null)
- BHmax_MGOe (number or null)
- Tc_C (number or null)

Text: {sample_abstract}"""

print("Running qwen2.5:3b locally...")
start = time.time()

response = ollama.chat(
    model="qwen2.5:3b",
    messages=[{"role": "user", "content": prompt}],
    format="json"
)

elapsed = time.time() - start
parsed = json.loads(response["message"]["content"])

print(f"\nTime taken: {elapsed:.2f} seconds")
print(json.dumps(parsed, indent=2))
