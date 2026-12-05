from transformers import AutoTokenizer, AutoModel
import torch

model_name = "m3rg-iitd/matscibert"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

text = "Sintered Nd14Fe79B7 magnets doped with Dy exhibit high coercivity Hcj of 18.5 kOe."
inputs = tokenizer(text, return_tensors="pt")

with torch.no_grad():
    outputs = model(**inputs)

print("Embedding shape:", outputs.last_hidden_state.shape)
