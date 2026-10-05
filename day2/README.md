# Day 2: Vector Databases & High-Performance Similarity Search with ChromaDB

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-purple.svg)](https://www.trychroma.com/)
[![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime-blue.svg)](https://onnxruntime.ai/)

An exploration of **Vector Databases**, moving beyond manual in-memory cosine math to scalable, automated document indexing and similarity search using **ChromaDB**.

---

## 📌 Overview

In [Day 1](../day1/README.md), we wrote our own cosine similarity function using NumPy. While this works well for a few sentences, it does not scale to real-world applications containing thousands or millions of documents. In-memory linear scans are slow, memory-intensive, and lack document lifecycle management.

In Day 2, we upgrade to **ChromaDB**, an open-source, AI-native embedding database:
1. We spin up an in-memory ChromaDB client.
2. We create a vector collection (`my_collection`).
3. We populate the collection with 20 real-world sentences spanning varied domains (cooking, travel, library, sports, science, tech).
4. ChromaDB automatically generates embeddings behind the scenes using its built-in ONNX embedding pipeline.
5. We run a natural language semantic query and observe how nearest-neighbor vector search identifies conceptually related documents even without keyword overlap.

---

## 🧠 Core Concepts

### 1. What is a Vector Database?
Unlike traditional relational databases (PostgreSQL, MySQL) that index numbers, strings, and foreign keys with B-Trees, a **Vector Database**:
- Stores high-dimensional vector embeddings.
- Indexes vectors using approximate nearest neighbor (ANN) graph algorithms like **HNSW** (Hierarchical Navigable Small World).
- Allows sub-millisecond retrieval of the most semantically similar items across millions of data points.

### 2. Built-in Embedding Pipeline
In `day2.py`, notice we do **not** import `SentenceTransformer` or write any tensor code!
When you pass raw strings to `collection.add(documents=...)` or `collection.query(query_texts=...)`, ChromaDB uses an optimized default embedding function (`all-MiniLM-L6-v2` compiled with ONNX runtime) to vectorize text transparently.

### 3. Distance Metrics
ChromaDB calculates the distance between query vectors and document vectors. By default, it uses **Squared L2 (Euclidean) distance**:
- **Lower distance = Closer semantic relationship** (higher similarity).
- **Higher distance = Greater divergence in meaning**.

---

## 🔄 Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Ingestion["Document Ingestion Phase"]
        A["20 Sample Documents\n(Cooking, Travel, Technology, etc.)"] --> B["Generate Unique IDs\n['id1', 'id2', ..., 'id20']"]
        B --> C["collection.add(ids=ids, documents=documents)"]
        C --> D["Built-in ChromaDB Embedding Engine\n(ONNX MiniLM-L6-v2)"]
        D --> E["In-Memory Vector Index\n(HNSW Graph Structure)"]
    end

    subgraph Query["Search & Retrieval Phase"]
        Q["User Query:\n'The chef added a pinch of saffron to the simmering rice'"] --> F["collection.query(query_texts=[...])"]
        F --> G["Embed Query to Vector"]
        G --> H["Vector Distance Calculation & Ranking\n(Top matches by lowest distance)"]
        E -.-> H
        H --> I["Structured JSON Result\n(IDs, Documents, Distances, Metadatas)"]
    end
```

---

## 📂 Directory Structure

```
day2/
├── day2.py          # ChromaDB collection & search script
├── README.md        # Comprehensive documentation
├── requirements.txt # Project dependencies
├── .gitignore       # Ignores venv and temporary files
└── venv/            # Python virtual environment (ignored)
```

---

## 🛠️ Prerequisites & Setup

### 1. Environment Requirements
- Python 3.10, 3.11, 3.12, or 3.13
- C++ build tools (usually pre-bundled on Windows/macOS/Linux for ChromaDB ONNX wheels)

### 2. Virtual Environment Setup

**Windows (PowerShell):**
```powershell
# Navigate to the day2 folder
cd C:\Education\vs\project\day2

# Create virtual environment (if not already present)
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
cd day2
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Or install directly: `pip install chromadb`)*

---

## 🔍 Code Walkthrough (`day2.py`)

Here is an annotated breakdown of the implementation:

```python
import chromadb

# 1. Instantiate an in-memory ChromaDB client
# Runs entirely in RAM - lightweight and perfect for development/testing
chroma_client = chromadb.Client()

# 2. Create a new vector collection
collection = chroma_client.create_collection("my_collection")

# 3. Define 20 diverse sentences covering multiple topics
documents = [
    "The coffee shop on the corner serves the best espresso in town",
    "She packed her suitcase for a trip to the mountains",
    "The old library smelled of dust and aging paper",
    "He fixed the leaky faucet in the kitchen last weekend",
    "A gentle breeze drifted through the open window",
    "The stock market saw a sharp decline after the announcement",
    "Children played soccer in the park until sunset",
    "The chef added a made a burger at the night",                # id8 - Cooking context
    "Scientists discovered a new species of frog in the rainforest",
    "The marathon runner trained for six months before the race",
    "Her favorite novel was lying open on the nightstand",
    "The mechanic replaced the car's worn-out brake pads",
    "Thunder rumbled in the distance as the storm approached",
    "The startup raised funding to expand into new markets",
    "He learned to play the guitar during the summer break",
    "The museum unveiled a new exhibit on ancient Egypt",
    "A flock of geese flew south as winter approached",
    "The bakery's fresh bread sold out within an hour",          # id18 - Food context
    "She studied all night for her chemistry final exam",
    "The hikers reached the summit just before noon"
]

# 4. Generate unique string IDs for each document ('id1' to 'id20')
ids = [f"id{i+1}" for i in range(len(documents))]

# 5. Index the documents into the collection
# Embeddings are computed and stored automatically
collection.add(
    ids=ids,
    documents=documents
)

# 6. Query the database using a culinary-themed prompt
results = collection.query(
    query_texts=["The chef added a pinch of saffron to the simmering rice"]
)

# 7. Print the query result dictionary
print(results)
```

---

## 🚀 Running the Script & Expected Output

### Execute:
```bash
python day2.py
```

### Actual Output:
```json
{
  "ids": [
    ["id8", "id4", "id19", "id11", "id12", "id5", "id1", "id18", "id2", "id13"]
  ],
  "distances": [
    [1.33858, 1.57651, 1.62012, 1.66842, 1.75317, 1.76631, 1.77976, 1.81279, 1.82798, 1.84113]
  ],
  "documents": [
    [
      "The chef added a made a burger at the night",
      "He fixed the leaky faucet in the kitchen last weekend",
      "She studied all night for her chemistry final exam",
      "Her favorite novel was lying open on the nightstand",
      "The mechanic replaced the car's worn-out brake pads",
      "A gentle breeze drifted through the open window",
      "The coffee shop on the corner serves the best espresso in town",
      "The bakery's fresh bread sold out within an hour",
      "She packed her suitcase for a trip to the mountains",
      "Thunder rumbled in the distance as the storm approached"
    ]
  ],
  "metadatas": [[null, null, null, null, null, null, null, null, null, null]],
  "embeddings": null,
  "uris": null,
  "data": null,
  "included": ["metadatas", "documents", "distances"]
}
```

### 📊 Result Analysis:
- **Top 1 Result (`id8`)**: *"The chef added a made a burger at the night"* has the **lowest distance (`1.33858`)**. Despite the query talking about "saffron" and "simmering rice", ChromaDB correctly recognized the shared semantic context of a **chef preparing food**.
- **Top 2 Result (`id4`)**: *"He fixed the leaky faucet in the kitchen last weekend"* has the second lowest distance (`1.57651`), as "kitchen" is semantically proximate to cooking and preparing meals.
- Notice how unrelated items like frog species or stock market movements were filtered out or given much higher distances!

---

## ⚙️ Key ChromaDB Methods Reference

| Method | Purpose | Example |
| :--- | :--- | :--- |
| `chromadb.Client()` | Initializes ephemeral in-memory database | `client = chromadb.Client()` |
| `chromadb.PersistentClient(path="...")` | Initializes persistent database on disk | `client = chromadb.PersistentClient(path="./db")` |
| `client.create_collection("name")` | Creates a new named collection | `collection = client.create_collection("articles")` |
| `collection.add(...)` | Indexes documents with IDs and optional metadata | `collection.add(ids=["1"], documents=["Text..."])` |
| `collection.query(...)` | Semantic similarity search against indexed vectors | `collection.query(query_texts=["..."], n_results=5)` |

---

## ⚠️ Troubleshooting & FAQ

| Problem | Cause | Solution |
| :--- | :--- | :--- |
| `ModuleNotFoundError: No module named 'chromadb'` | ChromaDB not installed in active environment | Run `pip install chromadb` |
| `Anonymized telemetry` banner | ChromaDB collects anonymous usage telemetry by default | To silence, set env variable `ANONYMIZED_TELEMETRY=False` |
| Collection already exists error | Running `create_collection()` with an existing name | Use `client.get_or_create_collection("my_collection")` |

---

## ⏭️ Next Step
Now that you have mastered storing and querying vector embeddings in a vector database, proceed to **[Day 3](../day3/README.md)** to build a complete **Retrieval-Augmented Generation (RAG) System** that extracts PDF documents, chunks text, queries ChromaDB, and uses **Google Gemini** to generate grounded answers!
