import json
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

model_name = "m3rg-iitd/matscibert"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)
model.eval()  # Evaluation mode (dropout off)

def get_embedding(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Mean Pooling: har word ke vector ka average (attention_mask se sirf asli words lete huye)
    token_embeddings = outputs.last_hidden_state
    mask = inputs["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * mask, dim=1)
    sum_mask = torch.clamp(mask.sum(dim=1), min=1e-9)
    return sum_embeddings / sum_mask

# Ek ideal experimental NdFeB paper ka reference abstract
reference_abstract = (
    "Sintered Nd-Fe-B permanent magnets were prepared by powder metallurgy and grain boundary diffusion "
    "using TbH2/DyF3. Microstructural characterization revealed core-shell Nd2Fe14B grains. "
    "Intrinsic coercivity Hcj increased to 22.5 kOe, remanence Br was 1.32 T, and (BH)max reached 42 MGOe."
)
ref_emb = get_embedding(reference_abstract)

with open("ndfeb_openalex.json", "r", encoding="utf-8") as f:
    papers = json.load(f)

scored_papers = []
for i, p in enumerate(papers):
    if not isinstance(p, dict) or not p.get("abstract"):
        continue
    emb = get_embedding(p["abstract"])
    sim_score = F.cosine_similarity(ref_emb, emb).item()
    p["similarity_score"] = round(sim_score, 4)
    scored_papers.append(p)
    if (i + 1) % 100 == 0:
        print(f"Processed {i + 1}/{len(papers)}...")
# Score ke hisab se highest se lowest sort karein
scored_papers.sort(key=lambda x: x["similarity_score"],reverse=True)
high_rel = [p for p in scored_papers if p["similarity_score"] >= 0.81]
with open("filtered_ndfeb.json", "w", encoding="utf-8") as f:
    json.dump(high_rel, f, indent=2)

print(f"\nTotal scored: {len(scored_papers)} | Kept (>=0.81): {len(high_rel)}")
if high_rel:
    print("Top paper:", high_rel[0]["similarity_score"], "|", high_rel[0]["title"])
    print("Lowest kept:", high_rel[-1]["similarity_score"], "|", high_rel[-1]["title"])
