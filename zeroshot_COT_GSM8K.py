import pandas as pd
import re
from tqdm import tqdm
import ollama

df = pd.read_parquet("GSM8K.parquet")
df = df.sample(frac=0.25, random_state=42).reset_index(drop=True)

# Trigger configuration
cot_trigger = "Let's think step by step."
answer_trigger = "Therefore, the answer (arabic numerals) is"

correct = 0
total = 0

for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating Zero-Shot CoT GSM8K"):
    question = row["question"]
    gold_answer = row["answer"]

    # Extract gold final answer from '####'
    gold_match = re.search(r"####\s*([\d\.\-]+)", gold_answer)
    gold_final = gold_match.group(1).strip() if gold_match else "N/A"

    # Step 1: Get reasoning
    step1_prompt = f"Q: {question}\nA: {cot_trigger}"
    reasoning = ollama.chat(
        model='mistral',
        messages=[{"role": "user", "content": step1_prompt}]
    )['message']['content'].strip()

    # Step 2: Extract final answer
    step2_prompt = f"{step1_prompt} {reasoning} {answer_trigger}"
    raw_response = ollama.chat(
        model='mistral',
        messages=[{"role": "user", "content": step2_prompt}]
    )['message']['content'].strip()

    # Step 3: Clean prediction
    answer_text = "N/A"
    match = re.search(r"The answer is ([\d\.\-]+)", raw_response)
    if match:
        answer_text = match.group(1)
    else:
        raw_response = raw_response.replace(",", "")
        found_numbers = [s for s in re.findall(r"-?\d+\.?\d*", raw_response)]
        if found_numbers:
            answer_text = found_numbers[0]

    is_correct = answer_text == gold_final
    correct += is_correct
    total += 1

    # Show progress
    print(f"\nQ{idx+1}: {question}")
    print(f"Reasoning: {reasoning}")
    print(f"Answer: {raw_response}")
    print(f"Predicted: {answer_text} | Gold: {gold_final}")
    print(f"Correct: {is_correct}")

# Final Accuracy
accuracy = (correct / total) * 100
print(f"\n Final Accuracy on {total} samples: {accuracy:.2f}%")
