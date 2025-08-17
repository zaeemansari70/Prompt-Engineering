import pandas as pd
import re
from tqdm import tqdm
import ollama

# Load dataset
df = pd.read_parquet("coinflip.parquet")
df = df.sample(frac=0.25, random_state=42).reset_index(drop=True)

# Answer trigger for zero-shot
answer_trigger = "The answer (Yes or No) is"

# Track accuracy
correct = 0
total = 0

# Evaluation loop
for idx, row in tqdm(df.iterrows(), total=len(df), desc="Zero-Shot Evaluation Coinflip"):
    question = row["inputs"].strip()
    gold = row["targets"].strip().lower()

    # Zero-shot prompt
    prompt = f"Q: {question}\nA: {answer_trigger}"
    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )['message']['content'].strip()

    # Answer cleansing
    pred = response.lower()
    pred = re.sub(r"[\"\'\n\.\s:,\r]", " ", pred)
    pred = pred.split()
    pred = [i for i in pred if i in ("yes", "no")]
    pred = pred[0] if pred else "N/A"

    is_correct = pred == gold
    correct += is_correct
    total += 1

    # Intermediate output
    print(f"\n Question {idx + 1}")
    print(f"Model Response: {response}")
    print(f"Prediction: {pred} | Gold: {gold} | Correct: {is_correct}")

# Final score
accuracy = (correct / total) * 100
print(f"\n Accuracy on {total} examples: {accuracy:.2f}%")
