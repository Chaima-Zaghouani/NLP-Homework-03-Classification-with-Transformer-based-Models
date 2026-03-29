# NLP-Homework-03-Classification-with-Transformer-based-Models

**Course:** NLP — Winter 2026

**Dataset:** [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) (HuggingFace)

**Task:** Emotion classification (classify short English texts into one of 6 emotions: sadness, joy, love, anger, fear, surprise)

---

## What This Project Does

This project compares multiple approaches to text classification:

1. Fine-tuning pre-trained transformer models (DistilBERT and RoBERTa) using LoRA/PEFT
2. Zero-shot classification using two LLMs (Groq API and Ollama locally)
3. Traditional Bag-of-Words baselines (TF-IDF + Logistic Regression)
4. Heuristic baselines (majority class and random)

---

## Repository Structure

```
├── README.md                          ← you are here
├── Report.md                          ← full written report (7 sections)
├── Code/
│   ├── HW03_Classification_with_Transformer_based_Models.ipynb  ← main Colab notebook (all steps)
|   ├── hw03_ollama_local.py           ← Ollama Local Script
│   └── README.md                      ← instructions to run the code
├── Results/
│   ├── Figures/
│   │   └── final_results_chart.png    ← bar chart comparing all models
│   ├── Predictions/
│   │   ├── bow_logreg.json
│   │   ├── bow_naivebayes.json
│   │   ├── distilbert_lora.json
│   │   ├── groq_zeroshot.json
│   │   ├── majority_baseline.json
│   │   ├── ollama_zeroshot_local.json
│   │   ├── random_baseline.json
│   │   └── roberta_lora.json
│   └── Metrics/
│       └── evaluation_summary.csv    ← summary of all model performances
└── Dataset/
    ├── dataset_info.txt               ← dataset description and split sizes
    └── train_test_split.txt           ← class distribution in train and test
```

---

## Quick Summary of Results

| Model                            | Accuracy | Macro F1 |
| -------------------------------- | -------- | -------- |
| Fine-tuned: RoBERTa + LoRA       | 0.9215   | 0.8760   |
| Fine-tuned: DistilBERT + LoRA    | 0.9180   | 0.8735   |
| BOW: TF-IDF + LogReg             | 0.8305   | 0.7255   |
| Zero-shot: Groq (Llama-3.1-8B)   | 0.5670   | 0.4709   |
| Zero-shot: Ollama (Llama-3.2-3B) | 0.4585   | 0.4198   |
| Random Baseline                  | 0.1610   | 0.1427   |
| Majority Baseline                | 0.3475   | 0.0860   |

---

## Model Comparison (Macro F1)

![Model Comparison](Results/Figures/final_results_chart.png)

*Figure: Comparison of all models using Macro F1 score.*

Fine-tuned models significantly outperform all other approaches. See `Report.md` for detailed analysis.

---

## How to Run

See `Code/README.md` for step-by-step instructions.

**Requirements:**

* Google Colab (free tier with T4 GPU)
* Groq API key (free)
* Ollama installed locally

---

## Contact

Chaima Zaghouani

GitHub: [@Chaima-Zaghouani](https://github.com/Chaima-Zaghouani)
