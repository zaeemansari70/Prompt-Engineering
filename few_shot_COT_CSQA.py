import pandas as pd
import re
from tqdm import tqdm
import ollama

# Load dataset
df = pd.read_parquet("CSQA.parquet")
df = df.sample(frac=0.25, random_state=42).reset_index(drop=True)

# Few-shot exemplars
few_shot_examples = [
    (
        "The sanctions against the school were a punishing blow, and they seemed to what the efforts the school had made to change? (A) ignore. (B) enforce. (C) authoritarian. (D) yell at. (E) avoid.",
        "The answer is A."
    ),
    (
        "Sammy wanted to go to where the people were. Where might he go? (A) race track. (B) populated areas. (C) the desert. (D) apartment. (E) roadblock.",
        "The answer is B."
    )
]

# Triggers
reasoning_trigger = "Let's think step by step."
answer_trigger = "Therefore, among A through E, the answer is"

# Evaluation
correct = 0
total = 0

for idx, row in tqdm(df.iterrows(), total=len(df), desc="Few-shot CoT Evaluation CSQA"):
    question = row["question"]
    choices = row["choices"]
    gold = row["answerKey"].strip()

    # Build options string manually
    options = " ".join([f"({label}) {text}." for label, text in zip(choices["label"], choices["text"])])
    full_question = f"{question} {options}"

    # Step 1: Construct few-shot prompt with current question
    prompt = ""
    for ex_q, ex_a in few_shot_examples:
        prompt += f"Q: {ex_q}\nA: {ex_a}\n\n"
    prompt += f"Q: {full_question}\nA: {reasoning_trigger}"

    # Step 2: Get reasoning
    reasoning = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}]
    )['message']['content'].strip()

    # Step 3: Compose self-augmented answer extraction prompt
    step2_prompt = f"{prompt} {reasoning} {answer_trigger}"

    answer_response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": step2_prompt}]
    )['message']['content'].strip()

    # Step 4: Clean answer
    match = re.search(r"The answer is ([A-E])", answer_response)
    if match:
        pred = match.group(1)
    else:
        pred_list = re.findall(r'[A-E]', answer_response)
        pred = pred_list[0] if pred_list else "N/A"

    is_correct = pred == gold
    correct += is_correct
    total += 1

    # Print intermediate results
    print(f"\n Question {idx + 1}")
    print(f"Reasoning:\n{reasoning}")
    print(f"Answer Response: {answer_response}")
    print(f"Prediction: {pred} | Gold: {gold} | Correct: {is_correct}")

# Final Accuracy
accuracy = (correct / total) * 100
print(f"\n Accuracy on {total} examples: {accuracy:.2f}%")
