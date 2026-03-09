# Egyptian Arabic Sentiment Analysis

A fine-tuned transformer model for **sentiment analysis** on **Egyptian Arabic (Colloquial/Dialect)** text.  
The model classifies input text into sentiment categories: **Positive**, **Negative**, or **Neutral**.

---

## Model Details

| Field | Info |
|---|---|
| **HuggingFace Hub** | [ehab215/egyptian_sentiment_analysis](https://huggingface.co/ehab215/egyptian_sentiment_analysis) |
| **Language** | Arabic — Egyptian dialect (عامية مصرية) |
| **Task** | Text Classification / Sentiment Analysis |
| **Framework** | PyTorch + HuggingFace Transformers |

---

## Labels

| Label | Meaning |
|---|---|
| `POSITIVE` / `1` | Positive sentiment |
| `NEGATIVE` / `0` | Negative sentiment |
| `NEUTRAL` / `2` | Neutral sentiment *(if applicable)* |

---

## Installation

```bash
pip install transformers torch
```

---

## Quick Start

```python
from transformers import pipeline

# Load directly from HuggingFace Hub
sentiment = pipeline(
    "text-classification",
    model="ehab215/egyptian_sentiment_analysis"
)

# Egyptian Arabic examples
texts = [
    "الأكل ده كان تحفة بجد",        # The food was really great
    "الخدمة كانت وحشة جداً",         # The service was very bad
    "المنتج كويس",                    # The product is okay
]

for text in texts:
    result = sentiment(text)[0]
    print(f"Text   : {text}")
    print(f"Label  : {result['label']}")
    print(f"Score  : {result['score']:.4f}")
    print()
```

---

## Load Model Manually

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model_path = "."   # or "ehab215/egyptian_sentiment_analysis" to load from HuggingFace Hub

tokenizer = AutoTokenizer.from_pretrained(model_path)
model     = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()

def predict_sentiment(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    predicted_class = torch.argmax(logits, dim=1).item()
    id2label = model.config.id2label
    return id2label[predicted_class]

print(predict_sentiment("الأكل ده كان تحفة"))
```

---

## Files in This Repository

| File | Description |
|---|---|
| `config.json` | Model architecture configuration |
| `tokenizer_config.json` | Tokenizer settings |
| `vocab.txt` / `vocab.json` | Vocabulary files |
| `pytorch_model.bin` / `model.safetensors` | Model weights |
| `special_tokens_map.json` | Special tokens mapping |

---

## Use Cases

- Analyzing customer reviews written in Egyptian Arabic
- Social media monitoring (Twitter, Facebook posts)
- Product feedback classification
- Any NLP pipeline requiring Arabic/Egyptian dialect sentiment scoring

---

## Author

**Ehab** — [@ehab215](https://github.com/ehab215)  
HuggingFace: [ehab215](https://huggingface.co/ehab215)

---

## License

This project is released for educational and research purposes.  
If you use this model, a citation or credit is appreciated.
