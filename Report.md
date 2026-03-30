# NLP Homework 03 Classification-with-Transformer-based-Models

# Report — Emotion Classification Task (My Choice)

**Course:** NLP Winter 2026 

**Student:** Chaima Zaghouani

---

## 1. Dataset

I used the `dair-ai/emotion` dataset from HuggingFace. The task is to classify a short English text into one of six emotions: sadness, joy, love, anger, fear, and surprise. The input is a single sentence and the output is one of these six labels.

I chose accuracy and macro-averaged F1 as my evaluation metrics. Accuracy tells me how many examples I got right overall, but the dataset is imbalanced — joy makes up 33.5% of the training data while surprise is only 3.6%. If I just used accuracy, a model that ignores rare classes like surprise could still look decent. Macro F1 fixes this by averaging the F1 score across all six classes equally, so rare classes count just as much as common ones.

**Split sizes:**

| Split | Examples |
|-------|----------|
| Train | 16,000 |
| Validation | 2,000 |
| Test | 2,000 |

**Class distribution:**

| Label | Train Count | Train % | Test Count | Test % |
|-------|-------------|---------|------------|--------|
| sadness | 4,666 | 29.2% | 581 | 29.0% |
| joy | 5,362 | 33.5% | 695 | 34.8% |
| love | 1,304 | 8.2% | 159 | 8.0% |
| anger | 2,159 | 13.5% | 275 | 13.8% |
| fear | 1,937 | 12.1% | 224 | 11.2% |
| surprise | 572 | 3.6% | 66 | 3.3% |

---

## 2. Fine-tuned Models

I fine-tuned two pre-trained transformer models using LoRA (Low-Rank Adaptation) from the HuggingFace PEFT library.

**Model 1 — DistilBERT-base-uncased** 
DistilBERT is a smaller and faster version of BERT. It has 66 million parameters compared to BERT's 110 million, runs about 60% faster, and keeps roughly 97% of BERT's performance. It was pretrained on English Wikipedia and BooksCorpus using masked language modeling (MLM), where the model learns to predict randomly masked words in a sentence.

**Model 2 — RoBERTa-base** 
RoBERTa is an improved version of BERT trained with more data (160GB instead of 16GB), longer training, larger batch sizes, and without the Next Sentence Prediction objective that BERT used. These changes made it consistently outperform BERT on most benchmarks.

**Fine-tuning setup:** 
Instead of updating all the model weights (which would take too long on a free GPU), I used LoRA. LoRA freezes the original model weights and adds two small trainable matrices to each attention layer. Only these small matrices get updated during training — about 1% of the total parameters. This is much faster and uses less GPU memory while getting close to the performance of full fine-tuning.

Settings used:
- LoRA rank: 8, alpha: 16, dropout: 0.1
- Learning rate: 2e-4, weight decay: 0.01
- Batch size: 16, epochs: 3
- Best model selected based on validation macro F1

---

## 3. Zero-shot Classification with LLMs

I tested two generative LLMs without any training on the emotion task.

**Cloud model — Groq API (Llama-3.1-8B-Instant)** 
Groq offers a free API with fast inference. I used the `llama-3.1-8b-instant` model, which is Meta's Llama 3.1 with 8 billion parameters.

**Local model — Ollama (Llama-3.2-3B)** 
I ran Llama 3.2 (3 billion parameters, quantized to 4-bit) locally on my laptop using Ollama. Since the model runs locally and Colab cannot access localhost directly, I initially attempted to use ngrok to create a tunnel from my laptop to Colab. However, this approach was unstable for long runs. Therefore, the final evaluation was performed locally using a standalone Python script, which was more reliable.

**Prompt engineering:** 
I used the same prompt for both models:

```
System: You are an expert emotion classifier.
Your task is to classify the emotion expressed in a given text.
The possible emotion labels are: sadness, joy, love, anger, fear, surprise.
Rules:
- Output ONLY one single word from the list above.
- Do NOT add any explanation, punctuation, or extra text.
- If unsure, pick the closest emotion from the list.

User: Classify the emotion in this text: "{text}"
```

I tested this prompt on 10 training examples before running on the test set to make sure the parsing worked correctly.

**Output parsing:** 
Since LLMs return free text, I wrote a parser that lowercases the output, removes punctuation, and checks if any of the six label words appear in the response. If nothing matched, the output was marked as "unknown" and replaced with the majority class (joy) as a fallback. Groq had 48 unparseable outputs out of 2,000 (2.4%).

---

## 4. Baselines

**BOW Baseline — TF-IDF + Logistic Regression** 
I used scikit-learn's TfidfVectorizer with unigrams and bigrams (up to 50,000 features) combined with Logistic Regression (L2 regularization, C=1.0). The model is trained on the training split and evaluated on the test split. No neural networks, attention, or recurrence are involved.

I also trained a Naive Bayes variant as an extra comparison.

**Heuristic baselines:**
- *Majority class*: always predicts "joy" (the most frequent training class). Gets 34.8% accuracy but near-zero macro F1 since it ignores all other classes.
- *Random*: picks a class at random. Theoretical accuracy is 1/6 ≈ 16.7%.

---

## 5. Results

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Fine-tuned: RoBERTa + LoRA | 0.9215 | 0.8760 |
| Fine-tuned: DistilBERT + LoRA | 0.9180 | 0.8735 |
| BOW: TF-IDF + LogReg | 0.8305 | 0.7255 |
| Zero-shot: Groq (Llama-3.1-8B) | 0.5670 | 0.4709 |
| Zero-shot: Ollama (Llama-3.2-3B) | 0.4585 | 0.4198|
| Random Baseline | 0.1610 | 0.1427 |
| Majority Baseline | 0.3475 | 0.0860 |

**Analysis:**

Fine-tuned models clearly performed best. RoBERTa reached 92.2% accuracy and 0.876 macro F1, with DistilBERT close behind at 0.874. The gap between these and the BOW baseline (0.726 F1) shows that contextual representations from transformers capture things that simple word frequency counts miss — things like word order, negation, and context.

The BOW baseline still did surprisingly well at 0.726 macro F1, beating zero-shot LLMs by a significant margin. This is interesting because zero-shot LLMs are much larger and more capable in general, but they have no task-specific training. The TF-IDF model was directly optimized on 16,000 labeled examples, which clearly gives it an edge.

Zero-shot Groq (Llama-3.1-8B) only reached 0.47 macro F1. Looking at the per-class scores, it struggled most with "love" and "surprise" — likely because these emotions often require understanding subtle cues that a model with no task exposure finds hard to distinguish. The small Ollama model (3B parameters) was expected to perform worse than the 8B Groq model.

**Which approach would I recommend?**

For this specific task, I would recommend fine-tuned DistilBERT with LoRA. RoBERTa performs slightly better, but DistilBERT is 60% faster and the performance difference is small (0.874 vs 0.876 F1). If you need to deploy this in production, DistilBERT is much cheaper to run.

**Tradeoffs to consider:**

- *Compute*: Fine-tuning requires a GPU. Zero-shot only needs an API call. BOW runs on a CPU in seconds.
- *Cost*: Groq has a generous free tier. Running Ollama locally is free but uses your hardware. Training on Colab is free but takes time.
- *Privacy*: Sending text to Groq means your data leaves your machine. Ollama keeps everything local, which matters for sensitive data.
- *Maintenance*: A fine-tuned model needs to be retrained if the data changes. Zero-shot adapts to new label sets just by changing the prompt.

---

## 6. Reflection

The most surprising result was how well the simple TF-IDF + Logistic Regression baseline performed. I expected it to be far below the zero-shot LLMs, but it beat them by about 25 percentage points in macro F1. This was a good reminder that labeled data is extremely valuable — even a simple model trained on good data can outperform a powerful general model with no task-specific training.

The biggest technical challenge was connecting Ollama (running on my laptop) to Google Colab. I had to learn how to use ngrok to tunnel my localhost, configure Ollama to listen on all network interfaces instead of just localhost, and deal with several 403 and 404 errors along the way. In the end it worked, but it took significantly more time than expected.

Another challenge was keeping track of API deprecations. The `llama3-8b-8192` model on Groq was decommissioned and I had to switch to `llama-3.1-8b-instant`. Similarly, newer versions of the `transformers` library renamed some arguments (`evaluation_strategy` → `eval_strategy`, `tokenizer` → `processing_class` in Trainer), which caused errors that took debugging.

If I were to do this again, I would run the Ollama step locally in a Jupyter notebook from the start, rather than trying to connect it to Colab through a tunnel.

---

## 7. AI Use Disclosure

I used Claude (Anthropic) as an assistant throughout this assignment. Specifically:

- Claude helped me write and debug the training loop, LoRA configuration, and Trainer setup for Steps 2.
- Claude helped debug connection issues between Colab and the local Ollama server (ngrok setup, OLLAMA_HOST configuration).
- Claude helped me structure the code into clean, well-documented cells.
- Claude helped me identify and fix version compatibility errors in the HuggingFace Trainer API.

All code was run, tested, and understood by me. I reviewed every cell before running it and made modifications when the output didn't match what was expected. The final results, analysis, and writing in this report are my own.
