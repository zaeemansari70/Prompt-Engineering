import pandas as pd
import re
from tqdm import tqdm
import ollama

# Load the first 5 entries from the parquet file
df = pd.read_parquet("GSM8K.parquet")
df = df.sample(frac=0.25, random_state=42).reset_index(drop=True)

# Few-shot example from your image
few_shot_example = (
    "Q: Roger has 5 tennis balls. He buys 2 more cans of tennis balls. "
    "Each can has 3 tennis balls. How many tennis balls does he have now?\n"
    "A: Roger started with 5 balls. 2 cans of 3 tennis balls each is 6 tennis balls. "
    "5 + 6 = 11. The answer is 11.\n\n"
)

# Trigger and Answer Cleansing Configs
cot_trigger = "Let's think step by step."
answer_trigger = "Therefore, the answer (arabic numerals) is"

correct = 0
total = 0

for idx, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating Few-Shot CoT GSM8K"):
    question = row["question"]
    gold_answer = row["answer"]

    # Extract gold final answer (after '####')
    gold_match = re.search(r"####\s*([\d\.\-]+)", gold_answer)
    gold_final = gold_match.group(1).strip() if gold_match else "N/A"

    # Step 1: Reasoning generation using few-shot + cot trigger
    step1_prompt = few_shot_example + f"Q: {question}\nA: {cot_trigger}"
    reasoning = ollama.chat(
        model='mistral',
        messages=[{"role": "user", "content": step1_prompt}]
    )['message']['content'].strip()

    # Step 2: Final answer extraction with answer trigger
    step2_prompt = f"{step1_prompt} {reasoning} {answer_trigger}"
    raw_answer = ollama.chat(
        model='mistral',
        messages=[{"role": "user", "content": step2_prompt}]
    )['message']['content'].strip()

    # Step 3: Cleansing
    pred = "N/A"
    match = re.search(r"The answer is ([\d\.\-]+)", raw_answer)
    if match:
        pred = match.group(1)
    else:
        # Fallback cleansing
        raw_answer = raw_answer.replace(",", "")
        numbers = [s for s in re.findall(r'-?\d+\.?\d*', raw_answer)]
        if numbers:
            pred = numbers[0]

    is_correct = pred == gold_final
    correct += is_correct
    total += 1

    # Output results
    print(f"\n Question {idx + 1}: {question}")
    print(f"Reasoning: {reasoning}")
    print(f"Raw Answer: {raw_answer}")
    print(f"Predicted: {pred} |  Gold: {gold_final}")
    print(f"Correct: {is_correct}")

# Final accuracy
accuracy = (correct / total) * 100
print(f"\n Final Accuracy on {total} samples: {accuracy:.2f}%")
