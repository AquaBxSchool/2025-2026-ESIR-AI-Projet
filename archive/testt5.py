import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
torch.set_float32_matmul_precision('high')
tokenizer = AutoTokenizer.from_pretrained(
    "google-t5/t5-small"
    )
model = AutoModelForSeq2SeqLM.from_pretrained(
    "google-t5/t5-small",
    dtype=torch.bfloat16,
    device_map="cuda"
)

input_ids = tokenizer("translate English to German: The weather is nice today.", return_tensors="pt").to(model.device)

output = model.generate(**input_ids, cache_implementation="static")
print(tokenizer.decode(output[0], skip_special_tokens=True))