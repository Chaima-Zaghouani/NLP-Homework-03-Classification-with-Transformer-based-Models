import os
import json
import re
import time
import requests
import numpy as np
from datasets import load_dataset
from sklearn.metrics import classification_report, accuracy_score, f1_score

# ============================================================
# CONFIG
# ============================================================

OLLAMA_MODEL = "llama3.2"
OLLAMA_URL = "http://localhost:11434/api/generate"
OUTPUT_DIR = "predictions"
OUTPUT_FILE = "ollama_zeroshot_local.json"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# LOAD DATASET
# ============================================================

print("Loading dataset...")
dataset = load_dataset("dair-ai/emotion")

LABEL_NAMES = dataset["train"].features["label"].names
ID2LABEL = {i: name for i, name in enumerate(LABEL_NAMES)}
LABEL2ID = {name: i for i, name in enumerate(LABEL_NAMES)}

print(f"Labels: {LABEL_NAMES}")
print(f"Train size: {len(dataset['train'])}")
print(f"Test size : {len(dataset['test'])}")

# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_predictions(filename, instance_ids, model_id, preds, golds, raw_outputs):
    rows = []
    for i, pred, gold, raw in zip(instance_ids, preds, golds, raw_outputs):
        rows.append({
            "instance_id": int(i),
            "model_id": model_id,
            "prediction": pred,
            "gold": gold,
            "raw_output": raw,
        })

    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(rows)} predictions to: {path}")

# ============================================================
# PROMPTING
# ============================================================

SYSTEM_PROMPT = """You are an expert emotion classifier.

Your task is to classify the emotion expressed in a given text.

The possible labels are exactly:
sadness
joy
love
anger
fear
surprise

Rules:
- Output ONLY one label from the list above.
- Do NOT output any explanation.
- Do NOT output punctuation.
- Do NOT output a sentence.
- Return exactly one word only.
- If unsure, choose the single closest label from the list.
"""

def build_user_prompt(text: str) -> str:
    return f'Text: "{text}"\n\nLabel:'

# ============================================================
# PARSING
# ============================================================

def parse_label(raw_output: str) -> str:
    """
    Map raw model output to one of the valid labels.
    """
    cleaned = raw_output.strip().lower()
    cleaned = re.sub(r"[^\w\s]", "", cleaned)
    cleaned = cleaned.strip()

    # Exact match
    if cleaned in LABEL_NAMES:
        return cleaned

    # Match any valid label appearing in the output
    for label in LABEL_NAMES:
        if re.search(rf"\b{re.escape(label)}\b", cleaned):
            return label

    return "unknown"

def parser_sanity_check():
    test_cases = [
        ("Joy", "joy"),
        (" sadness ", "sadness"),
        ("I think fear", "fear"),
        ("The answer is love.", "love"),
        ("surprise!", "surprise"),
        ("blah blah", "unknown"),
    ]

    print("\nParser sanity check:")
    all_ok = True
    for raw, expected in test_cases:
        result = parse_label(raw)
        ok = result == expected
        all_ok = all_ok and ok
        print(f"  {'OK' if ok else 'FAIL'} | raw='{raw}' -> parsed='{result}' | expected='{expected}'")

    if not all_ok:
        raise ValueError("Parser sanity check failed. Fix parse_label() first.")
    print("Parser looks good.\n")

# ============================================================
# OLLAMA CALL
# ============================================================

def call_ollama(text: str, retries: int = 3) -> str:
    full_prompt = f"{SYSTEM_PROMPT}\n\n{build_user_prompt(text)}"

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": full_prompt,
        "stream": False,
        "options": {
            "temperature": 0,
            "num_predict": 5,
        },
    }

    last_error = None

    for attempt in range(retries):
        try:
            resp = requests.post(
                OLLAMA_URL,
                json=payload,
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["response"].strip()

        except Exception as e:
            last_error = e
            print(f"  Attempt {attempt + 1}/{retries} failed: {e}")
            time.sleep(2)

    print(f"  Returning 'unknown' after failure: {last_error}")
    return "unknown"

# ============================================================
# CONNECTION TEST
# ============================================================

def test_ollama_connection():
    print("Testing local Ollama connection...")
    try:
        r = requests.get("http://localhost:11434", timeout=10)
        print("Connected to local Ollama.")
        return True
    except Exception as e:
        print(f"Could not connect to Ollama at localhost:11434 -> {e}")
        print("Make sure 'ollama serve' is running.")
        return False

# ============================================================
# QUICK SAMPLE TEST
# ============================================================

def preview_prompt():
    sample = dataset["train"][0]
    print("Prompt preview:")
    print("----- SYSTEM -----")
    print(SYSTEM_PROMPT)
    print("----- USER -----")
    print(build_user_prompt(sample["text"]))
    print("Expected label:", ID2LABEL[sample["label"]])
    print()

def quick_test(n: int = 10):
    print(f"Quick test on {n} training examples...\n")
    for ex in dataset["train"].select(range(n)):
        raw = call_ollama(ex["text"])
        parsed = parse_label(raw)
        gold = ID2LABEL[ex["label"]]
        status = "OK" if parsed == gold else "WRONG"

        print(f"[{status}] raw='{raw}' parsed='{parsed}' gold='{gold}'")
        print(f"Text: {ex['text'][:100]}")
        print()

# ============================================================
# FULL EVALUATION
# ============================================================

def evaluate_full_test():
    test_texts = dataset["test"]["text"]
    test_labels = dataset["test"]["label"]
    test_ids = list(range(len(test_labels)))
    gold_names = [ID2LABEL[g] for g in test_labels]

    raw_outputs = []
    parsed_outputs = []

    print("Running Ollama on full test set...")
    print("Progress shown every 100 examples.\n")

    for i, text in enumerate(test_texts):
        raw = call_ollama(text)
        parsed = parse_label(raw)

        raw_outputs.append(raw)
        parsed_outputs.append(parsed)

        if (i + 1) % 100 == 0:
            unknown_so_far = parsed_outputs.count("unknown")
            print(f"[{i+1:>4}/{len(test_texts)}] unknowns so far: {unknown_so_far}")

    unknown_count = parsed_outputs.count("unknown")
    print(f"\nDone. Unparseable outputs: {unknown_count}/{len(test_texts)}")

    # Fallback: majority class from training set
    train_labels = dataset["train"]["label"]
    majority_label_id = np.bincount(train_labels).argmax()
    majority_label_name = ID2LABEL[int(majority_label_id)]

    final_preds = [
        p if p != "unknown" else majority_label_name
        for p in parsed_outputs
    ]

    acc = accuracy_score(gold_names, final_preds)
    macro_f1 = f1_score(
        gold_names,
        final_preds,
        average="macro",
        labels=list(LABEL_NAMES),
    )

    print("\n" + "=" * 60)
    print(f"Ollama ({OLLAMA_MODEL}) — Zero-shot Results")
    print("=" * 60)
    print(f"Accuracy : {acc:.4f} ({acc * 100:.2f}%)")
    print(f"Macro F1 : {macro_f1:.4f}")
    print(f"Unknowns : {unknown_count}")
    print(f"Fallback used for unknowns: {majority_label_name}")
    print()

    print("Classification Report:")
    print(classification_report(
        gold_names,
        final_preds,
        labels=list(LABEL_NAMES),
        digits=4
    ))

    save_predictions(
        filename=OUTPUT_FILE,
        instance_ids=test_ids,
        model_id=f"ollama_{OLLAMA_MODEL}",
        preds=final_preds,
        golds=gold_names,
        raw_outputs=raw_outputs,
    )

    return {
        "model": f"ollama_{OLLAMA_MODEL}",
        "accuracy": acc,
        "macro_f1": macro_f1,
        "unknown_count": unknown_count,
        "fallback_label": majority_label_name,
    }

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    parser_sanity_check()
    preview_prompt()

    if not test_ollama_connection():
        raise SystemExit("Stop: Ollama is not reachable.")

    quick_test(n=10)
    results = evaluate_full_test()

    print("\nFinal summary:")
    print(results)
