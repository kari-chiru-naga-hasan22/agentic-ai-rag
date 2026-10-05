# Day 3: End-to-End Document RAG Pipeline with ChromaDB & Google Gemini

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![ChromaDB](https://img.shields.io/badge/Vector%20DB-ChromaDB-purple.svg)](https://www.trychroma.com/)
[![Google Gemini](https://img.shields.io/badge/LLM-Google%20Gemini%20API-4285F4.svg)](https://ai.google.dev/)
[![PyPDF](https://img.shields.io/badge/Parser-PyPDF-green.svg)](https://pypdf.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A complete, production-grade **Retrieval-Augmented Generation (RAG)** pipeline. This project ingests real-world multi-page PDF documents (Job Descriptions), chunks them using a sliding-window technique, indexes them into a **ChromaDB** vector database, retrieves the most relevant context, and uses **Google Gemini** to synthesize accurate, grounded answers without hallucinations.

---

## 📌 Overview

Large Language Models (LLMs) like Gemini are brilliant general reasoners, but they suffer from two major challenges:
1. **Knowledge Cutoff**: They cannot know about private, internal, or recently updated documents.
2. **Hallucination**: When asked about specific unlearned details, they may generate plausible-sounding falsehoods.

**Retrieval-Augmented Generation (RAG)** solves this by feeding the LLM relevant source text at query time. In Day 3, we build the entire pipeline from scratch:
- **PDF Extraction**: Extract raw text from multiple real-world PDF documents.
- **Sliding-Window Chunking**: Break large documents into manageable segments with overlap to preserve semantic continuity.
- **Vector Indexing**: Store chunks and metadata in ChromaDB.
- **Semantic Retrieval**: Fetch the top 3 most relevant chunks based on user questions.
- **Grounded Prompting**: Inject strict guardrails into the prompt instructing the model to rely only on the retrieved context.
- **LLM Synthesis & Metadata**: Query Google Gemini (`gemini-3.8-flash`) and inspect response candidates and token consumption.

---

## 🔄 Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Ingestion["1. Document Ingestion & Chunking"]
        PDF1["PDF Job Descriptions (1..10)"] -->|Extract Text| EXT["pypdf.PdfReader"]
        EXT --> TXT["Consolidated Text Stream"]
        TXT --> CHK["chunk_text(text, chunk_size=300, overlap=50)\nSliding Window Chunker"]
        CHK --> CHUNKS["Text Chunks + Metadata\n[{source: chunk_0}, {source: chunk_1}, ...]"]
        CHUNKS --> VDB[("ChromaDB Vector Store\nCollection: 'job_descriptions'")]
    end

    subgraph QueryPipeline["2. Retrieval & Grounded Generation"]
        USER["User Query\ne.g., 'What skills are needed for a Frontend Developer?'"] --> QRY["Vector Similarity Search\ncollection.query(n_results=3)"]
        VDB -.-> QRY
        QRY --> TOP["Top 3 Context Chunks\nwith Source Provenance"]
        
        TOP --> PROMPT["Prompt Engineering:\n- Strict Grounding Instruction\n- Injected Context\n- User Question"]
        USER --> PROMPT
        
        PROMPT --> GEMINI["Google Gemini LLM\n(gemini-3.8-flash)"]
        GEMINI --> OUT["Grounded Answer + Token Usage Metadata"]
    end
```

---

## 🧠 Core Engineering Concepts

### 1. Sliding-Window Text Chunking
LLMs and embedding models have input length boundaries. Feeding entire documents into an embedding model dilutes specificity.
`day3.py` implements a sliding-window chunker:
```python
def chunk_text(text, chunk_size=300, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap   # Slide forward by (chunk_size - overlap)
    return chunks
```
- **Chunk Size (`300` characters)**: Ensures each chunk captures a focused topic or requirement.
- **Overlap (`50` characters)**: Prevents critical information from being severed mid-sentence at chunk boundaries, ensuring continuous semantic context.

### 2. Context Grounding & Anti-Hallucination Guardrails
To prevent the model from guessing or relying on prior training data, the prompt enforces strict epistemic bounds:
```text
Answer the following question based on the context provided.
If the answer is not contained within the context, say 'I don't know'.
```
If a user asks about a job role not present in the PDFs, the model refuses to fabricate an answer and replies with `"I don't know"`.

### 3. Observability & Token Usage
The Gemini API returns comprehensive telemetry including:
- `prompt_token_count`: Number of tokens in system instructions, context, and question.
- `candidates_token_count`: Number of tokens generated in the answer.
- `total_token_count`: Total billable token consumption.
- Safety ratings and finish reason (`STOP`, `MAX_TOKENS`, etc.).

---

## 📂 Directory Structure

```
day3/
├── day3.py          # Full RAG implementation script
├── README.md        # Comprehensive documentation
├── requirements.txt # Project dependencies
├── .env.example     # Environment template for API keys
├── .env             # Your local API key (git-ignored)
├── .gitignore       # Ignores .env and venv
└── venv/            # Python virtual environment (ignored)
```

---

## 🛠️ Prerequisites & Setup

### 1. Requirements
- Python 3.10+
- A Google Gemini API Key (obtain free from [Google AI Studio](https://aistudio.google.com/))
- PDF files to index (configured to 10 sample Job Descriptions)

### 2. Virtual Environment Setup

**Windows (PowerShell):**
```powershell
# Navigate to day3
cd C:\Education\vs\project\day3

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
cd day3
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy the example environment file and insert your Gemini API Key:

```powershell
# Windows
Copy-Item .env.example .env

# macOS / Linux
cp .env.example .env
```

Open `.env` and set your key:
```env
GEMINI_API_KEY=AIzaSyYourActualGeminiApiKeyHere
```

> [!IMPORTANT]
> Never commit your `.env` file to version control. It is already included in `.gitignore`.

---

## 🔍 Code Walkthrough (`day3.py`)

Here is an annotated breakdown of each component:

### Step 1: Environment & API Initialization
```python
import os
import chromadb
from dotenv import load_dotenv
import google.generativeai as genai
from pypdf import PdfReader

# Load API key securely from .env
load_dotenv()
genai.configure(api_key=os.environ["GEMINI_API_KEY"])

# Initialize in-memory ChromaDB client
chromadb_client = chromadb.Client()
```

### Step 2: Custom Text Chunker
```python
def chunk_text(text, chunk_size=300, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks
```

### Step 3: PDF Document Ingestion
```python
# List of PDF file paths
jds = [
    "path/to/01_Software_Developer_Job_Description.pdf",
    "path/to/02_Data_Analyst_Job_Description.pdf",
    # ... up to 10 PDFs
]

# Read text from all pages across every PDF
full_txt = ""
for pdf in jds:
    reader = PdfReader(pdf)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    full_txt += text
```

### Step 4: Indexing into ChromaDB
```python
chunks = chunk_text(full_txt)

# Create ChromaDB collection
collection = chromadb_client.create_collection("job_descriptions")

# Index chunks with provenance metadata
collection.add(
    documents=chunks,
    metadatas=[{"source": f"chunk_{i}"} for i in range(len(chunks))],
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)
```

### Step 5: Interactive Query & Vector Retrieval
```python
user_question = input("Please enter your question: ")

# Retrieve top 3 most relevant chunks
results = collection.query(
    query_texts=[user_question],
    n_results=3
)

# Format retrieved context with source attribution
context = "\n\n".join(
    f"Source: {meta['source']}\nContent: {doc}"
    for doc, meta in zip(results['documents'][0], results['metadatas'][0])
)
```

### Step 6: Grounded Prompt Synthesis & Gemini Inference
```python
# Construct prompt with anti-hallucination guardrail
prompt = f"""Answer the following question based on the context provided. If the answer is not contained within the context, say 'I don't know'.

Context:
{context}

Question: {user_question}
Answer:"""

# Call Google Gemini model
model = genai.GenerativeModel("gemini-3.8-flash")
response = model.generate_content(prompt)

# Display answer and telemetry
print(response.text)
print(response.usage_metadata)
```

---

## 🚀 Running the Script & Expected Output

### Execute:
```bash
python day3.py
```

### Interactive Run Example:
```text
Please enter your question: What are the key responsibilities of a Software Developer?

Answer:
Based on the provided context, the key responsibilities listed for the software development role are:
* Develop and maintain web and backend applications using modern programming practices.
* Translate business requirements into clean, testable code.
* Work closely with product, QA, and engineering teams to deliver scalable solutions.

--- Token Usage Metadata ---
prompt_token_count: 256
candidates_token_count: 104
total_token_count: 1199
```

### 🧪 Hallucination Test:
Try asking a question **outside** the PDF knowledge base:
```text
Please enter your question: What is the capital of Australia?

Answer:
I don't know.
```
Because of the strict guardrail instructions, the model refrains from answering using general knowledge and adheres strictly to the provided document context!

---

## 🔧 Customization & Configuration

### 1. Pointing to Your Own PDFs
In `day3.py`, modify the `jds` list to point to any PDFs on your machine or within the workspace:
```python
import glob

# Automatically index all PDFs in a local folder:
jds = glob.glob("./documents/*.pdf")
```

### 2. Switching the Gemini Model
If `gemini-3.8-flash` is unavailable in your region or quota tier, switch to `gemini-1.5-flash` or `gemini-1.5-pro`:
```python
model = genai.GenerativeModel("gemini-1.5-flash")
```

### 3. Adjusting Chunk Size & Retrieval Depth
- For denser technical documents, increase `chunk_size` to `500` or `1000`.
- To provide more context to the LLM, increase `n_results=5` in `collection.query()`.

---

## ⚠️ Troubleshooting & FAQ

| Problem | Cause | Solution |
| :--- | :--- | :--- |
| `KeyError: 'GEMINI_API_KEY'` | Missing `.env` file or environment variable | Copy `.env.example` to `.env` and populate `GEMINI_API_KEY=...` |
| `FileNotFoundError: [Errno 2] No such file or directory` | PDF paths in `jds` do not exist on your computer | Update the `jds` array to point to valid PDF locations on your disk |
| `google.api_core.exceptions.InvalidArgument` | Invalid API key or model identifier | Verify your API key at [Google AI Studio](https://aistudio.google.com/) and verify model name |
| ChromaDB warning about telemetry | Standard anonymous telemetry warning | Harmless; silence by adding `export ANONYMIZED_TELEMETRY=False` |

## 🏆 Milestones Achieved So Far
You have progressed through:
1. **Day 1**: Low-level vector math and cosine similarity calculations.
2. **Day 2**: Scalable vector storage, indexing, and querying using ChromaDB.
3. **Day 3**: A production-ready Document RAG application uniting PDF extraction, sliding-window chunking, vector retrieval, and generative AI synthesis.

Stay tuned for upcoming milestones as we expand into Agentic AI, Tool Use, and Autonomous Workflows!

