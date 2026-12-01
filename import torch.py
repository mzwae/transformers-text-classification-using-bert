import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

model_name = "distilbert-base-cased-distilled-squad"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForQuestionAnswering.from_pretrained(model_name)
model.eval()

inputs = tokenizer(
    question,
    context,
    return_tensors="pt",
    truncation="only_second",
    max_length=512,
)

with torch.no_grad():
    outputs = model(**inputs)

answer_start = int(torch.argmax(outputs.start_logits))
answer_end = int(torch.argmax(outputs.end_logits)) + 1

answer = tokenizer.decode(
    inputs["input_ids"][0][answer_start:answer_end],
    skip_special_tokens=True,
)

print("Question:")
print(question)
print("\nAnswer:")
print(answer)