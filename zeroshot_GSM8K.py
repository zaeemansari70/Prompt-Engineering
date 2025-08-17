import pandas as pd
import ollama
import re
from tqdm import tqdm

# Load first 5 examples from GSM8K
df = pd.read_parquet("GSM8K.parquet")
df = df.sample(frac=0.25, random_state=42).reset_index(drop=True)

# Answer extraction trigger (no CoT)
answer_trigger = "The answer (arabic numerals) is"

correct = 0
total = 0

for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating Zero-Shot GSM8K"):
    question = row['question']
    gold_answer_text = row['answer']

    # Extract gold answer (after ####)
    gold_match = re.search(r"####\s*([\d\.\-]+)", gold_answer_text)
    gold_final = gold_match.group(1).strip() if gold_match else "N/A"

    # === Single Prompt ===
    full_prompt = f"Q: {question}\nA: {answer_trigger}"
    raw_response = ollama.chat(
        model='mistral',
        messages=[{"role": "user", "content": full_prompt}]
    )['message']['content'].strip()

    # === Robust Answer Extraction ===
    answer_text = "N/A"
    match = re.search(r"The answer is\s*([\d\.\-]+)", raw_response)
    if match:
        answer_text = match.group(1)
    else:
        cleaned = raw_response.replace(",", "")
        numbers = re.findall(r"-?\d+\.?\d*", cleaned[::-1])
        if numbers:
            answer_text = numbers[0][::-1]

    is_correct = answer_text == gold_final
    correct += is_correct
    total += 1

    # Show results
    print(f"\n Question {idx + 1}: {question}")
    print(f"Raw Output: {raw_response}")
    print(f"Parsed Prediction: {answer_text}")
    print(f"Gold Answer: {gold_final}")
    print(f"Correct: {is_correct}")

# Final accuracy
accuracy = (correct / total) * 100
print(f"\n Zero-Shot Accuracy on {total} samples: {accuracy:.2f}%")
