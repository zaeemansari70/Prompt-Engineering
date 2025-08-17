import pandas as pd
import re
from tqdm import tqdm
import ollama

# Load your coinflip dataset
df = pd.read_parquet("coinflip.parquet")
df = df.sample(frac=0.25, random_state=42).reset_index(drop=True)

# Few-shot examples from screenshot
few_shot_examples = [
    (
        "A coin is heads up. sager does not flip the coin. zyheir flips the coin. Is the coin still heads up?",
        "The answer is no."
    ),
    (
        "A coin is heads up. mailey does not flip the coin. maurisa does not flip the coin. Is the coin still heads up?",
        "The answer is yes."
    )
]

# Prompt triggers
reasoning_trigger = "Let's think step by step."
answer_trigger = "Therefore, the answer (Yes or No) is"

# Evaluation loop
correct = 0
total = 0

for idx, row in tqdm(df.iterrows(), total=len(df), desc="Few-shot CoT on Coinflip"):
    question = row["inputs"].strip()
    gold = row["targets"].strip().lower()

    # Build full prompt with few-shot + new question
    prompt = ""
    for ex_q, ex_a in few_shot_examples:
        prompt += f"Q: {ex_q}\nA: {ex_a}\n\n"
    prompt += f"Q: {question}\nA: {reasoning_trigger}"

    # Step 1: Generate reasoning
    reasoning = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )['message']['content'].strip()

    # Step 2: Answer extraction
    step2_prompt = f"{prompt} {reasoning} {answer_trigger}"
    answer_response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": step2_prompt}]
    )['message']['content'].strip()

    # Step 3: Clean answer (fallback if needed)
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
    print(f"Reasoning:\n{reasoning}")
    print(f"Answer Response: {answer_response}")
    print(f"Prediction: {pred} | Gold: {gold} | Correct: {is_correct}")

# Final accuracy
accuracy = (correct / total) * 100
print(f"\n Final Accuracy on {total} samples: {accuracy:.2f}%")
