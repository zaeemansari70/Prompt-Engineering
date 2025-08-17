import pandas as pd
import re
from tqdm import tqdm
import ollama

# Load the dataset
df = pd.read_parquet("CSQA.parquet")
df = df.sample(frac=0.25, random_state=42).reset_index(drop=True)

# Triggers
cot_trigger = "Let's think step by step."
answer_trigger = "Therefore, among A through E, the answer is"

correct = 0
total = 0

for idx, row in tqdm(df.iterrows(), total=len(df), desc="Zero-shot CoT Evaluation CSQA"):
    question = row["question"]
    choices = row["choices"]
    gold = row["answerKey"].strip()

    # Reconstruct input: question + choices only
    options = " ".join([f"({label}) {text}." for label, text in zip(choices["label"], choices["text"])])

    # Step 1: Reasoning generation
    step1_prompt = f"{question} {options} {cot_trigger}"
    reasoning = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": step1_prompt}]
    )['message']['content'].strip()

    # Step 2: Final answer extraction
    step2_prompt = f"{step1_prompt} {reasoning} {answer_trigger}"
    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": step2_prompt}]
    )['message']['content'].strip()

    # Cleansing logic
    match = re.search(r"The answer is ([A-E])", response)
    if match:
        pred = match.group(1)
    else:
        pred_list = re.findall(r"[A-E]", response)
        pred = pred_list[0] if pred_list else "N/A"

    is_correct = pred == gold
    correct += is_correct
    total += 1

    # Debug output
    print(f"\n Question {idx + 1}")
    print(f"Step 1 Prompt: {step1_prompt}")
    print(f"Reasoning: {reasoning}")
    print(f"Step 2 Response: {response}")
    print(f"Predicted: {pred} | Gold: {gold} | Correct: {is_correct}")

# Final accuracy
accuracy = (correct / total) * 100
print(f"\n Final Accuracy on {total} examples: {accuracy:.2f}%")
