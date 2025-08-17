import pandas as pd
import re
from tqdm import tqdm
import ollama

df = pd.read_parquet("CSQA.parquet")
df = df.sample(frac=0.25, random_state=42).reset_index(drop=True)

# Exact answer extraction trigger
answer_trigger = "Among A through E, the answer is"

correct = 0
total = 0

for idx, row in tqdm(df.iterrows(), total=len(df), desc="Zero-shot Evaluation CSQA"):
    question = row["question"]
    choices = row["choices"]
    gold = row["answerKey"]
    print("GOLD=", gold)

    # Only concatenate question and labeled options (no extra phrasing)
    options = " ".join([f"({label}) {text}." for label, text in zip(choices["label"], choices["text"])])
    prompt = f"{question} {options} {answer_trigger}"
    print("PROMPT", prompt)

    # Send to model
    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )['message']['content'].strip()

    # Try to extract direct prediction
    match = re.search(r"The answer is ([A-E])", response)
    if match:
        pred = match.group(1)
    else:
        # Fallback: first A–E capital letter from response
        fallback = re.findall(r"[A-E]", response)
        pred = fallback[0] if fallback else "N/A"

    is_correct = pred == gold
    correct += is_correct
    total += 1

    # Debug output
    print(f"\n Question {idx + 1}")
    print(f"Prompt: {prompt}")
    print(f"Response: {response}")
    print(f"Predicted: {pred} | Gold: {gold} | Correct: {is_correct}")

# Accuracy
accuracy = (correct / total) * 100
print(f"\n Final Accuracy on {total} examples: {accuracy:.2f}%")
