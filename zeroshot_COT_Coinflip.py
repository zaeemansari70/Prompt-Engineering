import pandas as pd
import re
from tqdm import tqdm
import ollama

# Load the dataset 
df = pd.read_parquet("coinflip.parquet")
df = df.sample(frac=0.25, random_state=42).reset_index(drop=True)

# Prompt triggers
reasoning_trigger = "Let's think step by step."
answer_trigger = "Therefore, the answer (Yes or No) is"

# Track accuracy
correct = 0
total = 0

# Evaluation loop
for idx, row in tqdm(df.iterrows(), total=len(df), desc="Zero-Shot CoT on Coinflip"):
    question = row["inputs"].strip()
    gold = row["targets"].strip().lower()

    # Step 1: Reasoning Extraction Prompt
    step1_prompt = f"Q: {question}\nA: {reasoning_trigger}"
    reasoning = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": step1_prompt}]
    )['message']['content'].strip()

    # Step 2: Final Answer Extraction Prompt
    step2_prompt = f"{step1_prompt} {reasoning} {answer_trigger}"
    answer_response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": step2_prompt}]
    )['message']['content'].strip()

    # Step 3: Clean answer (with fallback)
    pred = answer_response.lower()
    pred = re.sub(r"[\"\'\n\.\s:,\r]", " ", pred)
    pred = pred.split()
    pred = [i for i in pred if i in ("yes", "no")]
    pred = pred[0] if pred else "N/A"

    is_correct = pred == gold
    correct += is_correct
    total += 1

    # Print intermediate results
    print(f"\n Question {idx + 1}")
    print(f" Reasoning:\n{reasoning}")
    print(f" Answer Response: {answer_response}")
    print(f" Prediction: {pred} | Gold: {gold} | Correct: {is_correct}")

# Final accuracy
accuracy = (correct / total) * 100
print(f"\n Final Accuracy on {total} samples: {accuracy:.2f}%")
