# Day 1: Fundamentals of Text Embeddings & Semantic Search

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Sentence-Transformers](https://img.shields.io/badge/Library-Sentence--Transformers-orange.svg)](https://www.sbert.net/)
[![NumPy](https://img.shields.io/badge/Library-NumPy-013243.svg)](https://numpy.org/)

An introduction to the foundational concepts of Modern AI, Retrieval-Augmented Generation (RAG), and Semantic Search: **Text Embeddings** and **Vector Cosine Similarity**.

---

## 📌 Overview

Traditional search systems rely on exact keyword matching (like SQL `LIKE '%python%'` or basic string containment). If a user queries *"Is python a programming language?"*, keyword search might match documents that contain the word "python" even if the meaning is entirely unrelated (e.g., the snake species).

In Day 1, we implement **Semantic Search from scratch**:
1. We transform human-readable text into dense mathematical vectors (embeddings) using a pre-trained Transformer neural network (`all-MiniLM-L6-v2`).
2. We implement the mathematical **Cosine Similarity** formula using **NumPy** to calculate the semantic distance between the query and target sentences.
3. We rank the documents by relevance and discover how vectors capture semantic meaning rather than just raw keyword overlap.

---

## 🧠 Core Concepts

### 1. What is an Embedding?
An embedding is a numerical representation of text in a high-dimensional vector space. The `all-MiniLM-L6-v2` model maps every sentence to a **384-dimensional dense vector** of floating-point numbers:
```
"Python is a programming language"  ──►  [-0.042, 0.081, -0.019, ..., 0.054]  (384 floats)
```
Sentences with similar meanings are mapped closer together in this 384-dimensional space, regardless of the specific words used.

### 2. Cosine Similarity Formula
Cosine similarity measures the cosine of the angle between two multi-dimensional vectors $a$ and $b$:

$$\text{Cosine Similarity}(a, b) = \cos(\theta) = \frac{a \cdot b}{\|a\| \|b\|} = \frac{\sum_{i=1}^{n} a_i b_i}{\sqrt{\sum_{i=1}^{n} a_i^2} \sqrt{\sum_{i=1}^{n} b_i^2}}$$

- **Score = 1.0**: The vectors point in the identical direction (identical meaning).
- **Score = 0.0**: The vectors are orthogonal (no semantic relationship).
- **Score = -1.0**: The vectors point in opposite directions.

---

## 🔄 Architecture & Data Flow

```mermaid
flowchart TD
    A["Raw Sentences (Corpus)"] --> B["SentenceTransformer('all-MiniLM-L6-v2')"]
    Q["User Query:\n'Is python a programming language?'"] --> B
    
    B -->|Encode| C["Sentence Embeddings\n[N x 384 matrix]"]
    B -->|Encode| D["Query Embedding\n[1 x 384 vector]"]
    
    C --> E["Cosine Similarity Function\n(NumPy dot product / norms)"]
    D --> E
    
    E --> F["Similarity Scores (0.0 to 1.0)"]
    F --> G["Rank & Sort by Score Descending"]
    G --> H["Console Output (Ranked Results)"]
```

---

## 📂 Directory Structure

```
day1/
├── day1.py          # Main implementation script
├── README.md        # Comprehensive documentation
└── requirements.txt # Project dependencies
```

---

## 🛠️ Prerequisites & Setup

### 1. Environment Requirements
- Python 3.10, 3.11, 3.12, or 3.13
- A functional terminal (PowerShell, Command Prompt, or Bash)

### 2. Virtual Environment Setup

**Windows (PowerShell):**
```powershell
# Navigate to the day1 folder
cd C:\Education\vs\project\day1

# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
cd day1
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Or install directly: `pip install sentence-transformers numpy torch`)*

---

## 🔍 Code Walkthrough (`day1.py`)

Here is an annotated breakdown of the code:

```python
from sentence_transformers import SentenceTransformer
import numpy as np

# 1. Initialize the embedding model (downloads ~90MB weights on first run)
model = SentenceTransformer("all-MiniLM-L6-v2")

# 2. Define the sample document corpus and query
sentences = [
    "This is an example sentence",
    "Each sentence is converted.",
    "I know a programming language called python.",
    " Sentence embeddings are a numerical representation of sentences."
]
query = "Is python a programming language?"

# 3. Convert sentences and query into 384-dimensional embeddings
sentence_embeddings = model.encode(sentences)
query_embedding = model.encode([query])

# 4. Define mathematical cosine similarity using NumPy
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# 5. Compute the similarity score for each sentence against the query
score = [cosine_similarity(query_embedding[0], sentence_embedding) for sentence_embedding in sentence_embeddings]

# 6. Rank sentences in descending order of similarity score
ranked_sentences = sorted(zip(sentences, score), key=lambda x: x[1], reverse=True)

# 7. Display the ranked results
for sentence, score in ranked_sentences:
    print(f"Sentence: {sentence}, Score: {score:.4f}")
```

---

## 🚀 Running the Script & Expected Output

### Execute:
```bash
python day1.py
```

### Actual Output:
```text
Sentence: I know a programming language called python., Score: 0.8359
Sentence: Each sentence is converted., Score: 0.1485
Sentence:  Sentence embeddings are a numerical representation of sentences., Score: 0.1029
Sentence: This is an example sentence, Score: 0.0639
```

### 📊 Result Analysis:
1. **Top Match (`0.8359`)**: *"I know a programming language called python."* directly answers the conceptual query *"Is python a programming language?"* with very high semantic alignment.
2. **Intermediate Matches (`0.1485`, `0.1029`)**: Sentences discussing general sentence conversion and embeddings share minor lexical overlap (such as the word "sentence"), but have vastly lower similarity scores.
3. **Lowest Match (`0.0639`)**: Generic unrelated statement with nearly orthogonal embedding distance.

---

## ⚠️ Troubleshooting & FAQ

| Problem | Cause | Solution |
| :--- | :--- | :--- |
| `ModuleNotFoundError: No module named 'sentence_transformers'` | Dependencies not installed in active environment | Run `pip install sentence-transformers numpy torch` |
| First run takes 10-30 seconds | Hugging Face model downloading weights from Hugging Face Hub | Normal behavior; weights are cached locally in `~/.cache/huggingface/` for instant subsequent loads |
| `ExecutionPolicy` error on Windows PowerShell | PowerShell script execution disabled | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |

---

## ⏭️ Next Step
Once you understand raw embeddings and cosine similarity, proceed to **[Day 2](../day2/README.md)** to see how dedicated **Vector Databases (ChromaDB)** eliminate manual matrix operations and scale to millions of documents!
