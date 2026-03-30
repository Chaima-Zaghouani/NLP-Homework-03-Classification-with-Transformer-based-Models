# Code — How to Run

The project has two parts:
- A Jupyter notebook (`HW03_Classification_with_Transformer_based_Models.ipynb`) that runs in Google Colab and covers everything except the local Ollama part
- A Python script (`hw03_ollama_local.py`) that runs on your local machine for the Ollama zero-shot evaluation

---

## What You Need Before Starting

- A Google account to use Colab
- A free Groq API key from https://console.groq.com
- Ollama installed on your local machine (Linux instructions below)

---

## Part 1 — Google Colab Notebook

Open the notebook in Colab and run the sections in order.

### Section 1 — Dataset

This section loads the `dair-ai/emotion` dataset from HuggingFace, shows the class distribution for train and test splits, and computes the two heuristic baselines (majority class and random). It also creates the `predictions/` folder where all model outputs get saved as JSON files.

No GPU needed here.

### Section 2 — Fine-tuning

Before running this section, go to **Runtime → Change runtime type → T4 GPU**.

This section fine-tunes two models using LoRA (only about 1% of the parameters actually get updated, which makes it fast):
- DistilBERT-base-uncased — takes about 5–8 minutes on a free T4
- RoBERTa-base — takes about 8–12 minutes on a free T4

Both models train for 3 epochs and the best checkpoint is saved based on validation macro F1.

### Section 3 — Zero-shot with LLMs (Groq part)

1. Get your free API key from https://console.groq.com
2. Paste it into the cell where it says `GROQ_API_KEY = "..."`
3. Run the cells — the model used is `llama-3.1-8b-instant` running on Groq's servers
4. It goes through all 2,000 test examples, which takes about 10–15 minutes

The Ollama part is handled separately — see Part 2 below.

### Section 4 — BOW Baselines

No GPU needed. Runs in under 30 seconds.

Trains TF-IDF + Logistic Regression on the training split and evaluates on the test split. Also includes a Naive Bayes variant for extra comparison.

### Section 5 — Final Results Table

Loads all the saved JSON prediction files and computes accuracy and macro F1 for each model. Produces a sorted results table and saves a bar chart as `final_results_chart.png`.

Make sure you have run Part 2 (Ollama) and copied `ollama_zeroshot_local.json` to your `predictions/` folder before running this section, otherwise the Ollama row will be missing from the table.

All results in the final table are computed from saved JSON prediction files to ensure reproducibility.

---

## Part 2 — Ollama Local Script

The Ollama evaluation runs as a standalone Python script on your local machine, not inside Colab. This is because Ollama runs locally and connecting it to Colab through a tunnel (ngrok) turned out to be unreliable and caused the laptop to crash during long runs. Running it as a local script directly was much more stable.

**File:** `hw03_ollama_local.py`

### Setup

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull the model (about 2GB download)
ollama pull llama3.2

# Install Python dependencies
pip install datasets scikit-learn requests numpy
```

### Run

```bash
python hw03_ollama_local.py
```

The script will:
1. Run a quick sanity check on the output parser
2. Test the connection to Ollama
3. Run a quick test on 10 training examples
4. Run the full evaluation on all 2,000 test examples (takes 20–40 minutes depending on your machine)
5. Save predictions to `predictions/ollama_zeroshot_local.json`

### After it finishes

Copy the output file to your Colab session storage (or Google Drive), then re-run Section 5 in the notebook so the Ollama results appear in the final table.

---

## Output Files

After running everything, the `predictions/` folder will contain:

```
predictions/
├── majority_baseline.json
├── random_baseline.json
├── distilbert_lora.json
├── roberta_lora.json
├── groq_zeroshot.json
├── ollama_zeroshot_local.json
├── bow_logreg.json
└── bow_naivebayes.json
```

Each file follows this format:

```json
[
  {"instance_id": 0, "model_id": "distilbert_lora", "prediction": "sadness", "gold": "sadness"},
  ...
]
```


