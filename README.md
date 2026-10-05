# 🚀 Agentic AI & RAG: Hands-on Engineering Series

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Sentence-Transformers](https://img.shields.io/badge/Embeddings-Sentence--Transformers-orange.svg)](https://www.sbert.net/)
[![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-purple.svg)](https://www.trychroma.com/)
[![Google Gemini](https://img.shields.io/badge/LLM-Google%20Gemini%20API-4285F4.svg)](https://ai.google.dev/)
[![PyPDF](https://img.shields.io/badge/Document%20Parsing-PyPDF-green.svg)](https://pypdf.readthedocs.io/)
[![Status](https://img.shields.io/badge/Status-Actively%20Developing-brightgreen.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A structured, progressive daily engineering repository tracking the journey from foundational **Vector Math & Text Embeddings** to high-performance **Vector Databases**, **Production RAG Architectures**, and autonomous **Agentic AI Systems**.

Each day introduces a new practical milestone with runnable code, real datasets, comprehensive documentation, and architectural insights.

---

## 🗺️ Progressive Curriculum Roadmap

```mermaid
flowchart LR
    subgraph Phase1["Foundational Retrieval"]
        D1["Day 1: Embeddings & Vector Math\n(SentenceTransformers + NumPy)"]
        D2["Day 2: Scalable Vector Storage\n(ChromaDB Collections & ANN)"]
    end
    
    subgraph Phase2["Document RAG & LLMs"]
        D3["Day 3: End-to-End Document RAG\n(PDFs + Chunking + Gemini LLM)"]
    end

    subgraph Phase3["Advanced & Agentic AI (Ongoing)"]
        D4["Day 4+: Advanced Agentic Systems\n(Tool Calling, ReAct, Reranking, Multi-Agent)"]
    end
    
    D1 --> D2
    D2 --> D3
    D3 --> D4
```

| Day | Project & Focus | Core Technologies | Status | Documentation |
| :---: | :--- | :--- | :---: | :---: |
| **Day 1** | **Embeddings & Semantic Search**<br>Vectorize sentences and compute mathematical cosine similarity from scratch. | `sentence-transformers`, `numpy`, `torch` | ✅ Completed | [Day 1 README](./day1/README.md) |
| **Day 2** | **Vector Databases & ChromaDB**<br>Create vector collections, index documents with IDs, and perform nearest-neighbor queries. | `chromadb`, `onnxruntime` | ✅ Completed | [Day 2 README](./day2/README.md) |
| **Day 3** | **End-to-End Document RAG Pipeline**<br>Parse multi-page PDFs, sliding-window chunking, ChromaDB retrieval, and Gemini LLM synthesis. | `chromadb`, `pypdf`, `google-generativeai` | ✅ Completed | [Day 3 README](./day3/README.md) |
| **Day 4+** | **Agentic RAG & Advanced Architectures**<br>Agentic routing, tool use, re-ranking, query expansion, and multi-agent workflows. | *In Progress* | 🚧 Expanding | *Coming Soon* |

---

## 📂 Repository Structure

```
agentic-ai-rag/
│
├── day1/                               # Day 1: Embeddings & Cosine Math
│   ├── day1.py                         # Semantic search from scratch
│   ├── requirements.txt                # Day 1 dependencies
│   └── README.md                       # Comprehensive Day 1 guide
│
├── day2/                               # Day 2: Vector Database with ChromaDB
│   ├── day2.py                         # Vector collection & similarity query
│   ├── requirements.txt                # Day 2 dependencies
│   ├── .gitignore                      # Ignore venv & secrets
│   └── README.md                       # Comprehensive Day 2 guide
│
├── day3/                               # Day 3: Full RAG Pipeline with Gemini
│   ├── day3.py                         # PDF extraction, chunking & Gemini QA
│   ├── requirements.txt                # Day 3 dependencies
│   ├── .env.example                    # API key template
│   ├── .gitignore                      # Ignore .env & venv
│   └── README.md                       # Comprehensive Day 3 guide
│
├── .env.example                        # Root API key template
├── .gitignore                          # Global gitignore (venv, .env, pycache)
├── requirements.txt                    # Unified dependencies for all projects
└── README.md                           # Master repository documentation
```

---

## ⚡ Quickstart Guide

### 1. Clone the Repository
```bash
git clone https://github.com/kari-chiru-naga-hasan22/agentic-ai-rag.git
cd agentic-ai-rag
```

### 2. Set Up a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install All Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy the template and add your API Keys (e.g., Google Gemini for Day 3):

```powershell
# Windows
Copy-Item .env.example .env

# macOS / Linux
cp .env.example .env
```

Open `.env` and set:
```env
GEMINI_API_KEY=your_google_gemini_api_key_here
```
> Get a free API key at [Google AI Studio](https://aistudio.google.com/).

---

## 🏃 Running Each Day's Project

### Day 1: Text Embeddings & Cosine Similarity
Computes vector cosine similarity between queries and sentences using `all-MiniLM-L6-v2`.
```bash
python day1/day1.py
```
👉 [Read the detailed Day 1 Documentation](./day1/README.md)

---

### Day 2: ChromaDB Vector Storage & Search
Indexes 20 real-world sentences into an in-memory vector store and executes semantic nearest-neighbor retrieval.
```bash
python day2/day2.py
```
👉 [Read the detailed Day 2 Documentation](./day2/README.md)

---

### Day 3: Document RAG Pipeline with Gemini
Extracts Job Description PDFs, chunks them with a sliding window, indexes into ChromaDB, and answers user questions grounded in document context via Google Gemini.
```bash
python day3/day3.py
```
👉 [Read the detailed Day 3 Documentation](./day3/README.md)

---

## 📊 Summary of Concepts Mastered So Far

```
┌────────────────────────────────────────────────────────────────────────┐
│                        RAG CONCEPTUAL HIERARCHY                        │
├────────────────────────────────────────────────────────────────────────┤
│ Level 1: Dense Vectors & Math                                          │
│   • Text Embedding Models (MiniLM-L6-v2)                               │
│   • Vector Dot Products, Norms, Cosine Similarity                      │
│                                                                        │
│ Level 2: Scalable Storage & Retrieval                                  │
│   • Vector Databases vs Relational Databases                           │
│   • ChromaDB Collections, Embeddings Pipeline, Inverted Indexing       │
│   • Distance Metrics (L2 Euclidean vs Cosine Distance)                 │
│                                                                        │
│ Level 3: Production RAG Pipeline                                       │
│   • Document Ingestion & PyPDF Text Parsing                            │
│   • Sliding-Window Chunking (chunk_size=300, overlap=50)               │
│   • Provenance Metadata Tracking ({source: chunk_i})                   │
│   • Anti-Hallucination Grounded Prompt Engineering                     │
│   • LLM Generation & Token Observability (Google Gemini)               │
│                                                                        │
│ Level 4+: Agentic AI & Autonomous Systems (Upcoming)                  │
│   • Dynamic Tool Calling & Query Routing                               │
│   • Multi-Agent Collaboration & Self-Reflection                        │
│   • Context Re-Ranking & Advanced Evaluation (RAGAS)                  │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 🤝 Contributing & License
Contributions, feedback, and star ratings are welcome!
This project is open-source and licensed under the [MIT License](LICENSE).
