
# Code — How to Run

The entire project lives in one Jupyter notebook: `HW03_Classification.ipynb`. 
It is designed to run in **Google Colab**. The Ollama section runs locally on your machine.

---

## Before You Start

You need:
- A Google account (to use Colab)
- A free [Groq API key](https://console.groq.com) for the zero-shot section
- [Ollama](https://ollama.com) installed on your local machine for the local LLM section

---

## Steps in the Notebook

### Step 1 — Dataset
- Loads `dair-ai/emotion` from HuggingFace
- Shows class distribution for train and test splits
- Computes heuristic baselines (majority class and random)
- All predictions are saved to a `predictions/` folder as JSON files

### Step 2 — Fine-tuning (Run in Colab with GPU)
- Go to **Runtime → Change runtime type → T4 GPU** before running this section
- Trains DistilBERT-base-uncased with LoRA adapters (only 1% of parameters trained)
- Trains RoBERTa-base with LoRA adapters
- Each model trains for 3 epochs, takes about 5–10 minutes on a free T4

### Step 3 — Zero-shot with LLMs

**Groq (cloud API — runs in Colab):**
1. Get your free API key from https://console.groq.com
2. Paste it into the cell where it says `GROQ_API_KEY = "..."`
3. Run the cells — it queries `llama-3.1-8b-instant` on Groq's servers

**Ollama (local — runs on your machine):**
1. Install Ollama: `curl -fsSL https://ollama.com/install.sh | sh`
2. Pull the model: `ollama pull llama3.2`
3. Make Ollama accessible from outside: `sudo systemctl edit ollama` and add `Environment="OLLAMA_HOST=0.0.0.0"`, then restart
4. Expose it with ngrok: `ngrok http 11434`
5. Paste the ngrok URL into the notebook cell
6. Run the Ollama cells from Colab — they will talk to your local machine through the tunnel

### Step 4 — Baselines (BOW)
- No GPU needed, runs in under 30 seconds
- Trains TF-IDF + Logistic Regression on the training split
- Also trains TF-IDF + Naive Bayes as a second variant

### Step 5 — Final Results Table
- Loads all saved prediction JSON files
- Computes accuracy and macro F1 for every model
- Produces a sorted results table and a bar chart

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
├── ollama_zeroshot.json
├── bow_logreg.json
└── bow_naivebayes.json
```

Each file has the format:
```json
[
  {"instance_id": 0, "model_id": "distilbert_lora", "prediction": "sadness", "gold": "sadness"},
  ...
]
```
