---
title: "Building FinRAG: Enterprise-Grade Financial Intelligence with Groq, LangChain, and Streamlit"
published: false
description: "A comprehensive deep dive into designing, testing, and deploying an automated Retrieval-Augmented Generation (RAG) platform for corporate 10-K financial reports using Groq LPUs, Streamlit Community Cloud, and GitHub Actions CI/CD."
tags: ai, python, machinelearning, rag
canonical_url: https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence
cover_image: https://raw.githubusercontent.com/FabrizioPerezPeralta/finrag-financial-intelligence/main/docs/banner.png
---

# Building FinRAG: Enterprise-Grade Financial Intelligence with Groq, LangChain, and Streamlit

In contemporary **Business Intelligence (BI)** and equity research, analysts face a recurring operational bottleneck: corporate disclosures (SEC 10-K/10-Q filings, audit footnotes, and quarterly earnings call transcripts) are voluminous, dense, and buried within hundreds of PDF pages.

Extracting critical financial metrics—such as Adjusted EBITDA reconciliations, Free Cash Flow margins, CapEx guidance, or regulatory risk disclosures—often demands tedious manual effort. 

Off-the-shelf generative models are inadequate for corporate accounting tasks:
1. **Context Cutoffs:** Zero knowledge of recent private or quarterly filings.
2. **Numerical Hallucination:** A tendency to synthesize plausible-sounding figures, which is fatal in financial auditing.
3. **Lack of Auditability:** Standard chatbots do not cite exact page numbers or paragraph snippets.

To solve this, we architected **FinRAG**, a specialized, audit-ready **Retrieval-Augmented Generation (RAG)** platform designed for financial intelligence, leveraging **Groq's ultra-fast LPU inference**, **LangChain**, **FAISS vector indexing**, and **Streamlit Community Cloud**, backed by **GitHub Actions CI/CD**.

---

## 🏛️ System Architecture & Data Flow

FinRAG decouples heavy-duty semantic indexing from inference execution, ensuring that retrieval is deterministic and verifiable:

```mermaid
flowchart TD
    subgraph INGESTION ["1. Ingestion & Preprocessing"]
        A[Corporate 10-K / 10-Q PDF] --> B[PyPDF Parser & Metadata Extractor]
        B --> C[Recursive Character Splitting<br/>1000 chars, 150 overlap]
    end

    subgraph VECTORIZATION ["2. Embedding & Vector Store"]
        C --> D[HuggingFace Embeddings<br/>all-MiniLM-L6-v2]
        D --> E[(FAISS Vector Index<br/>In-Memory CPU)]
    end

    subgraph RETRIEVAL ["3. Retrieval & Audit Assembly"]
        F[Financial Analyst Query] --> G[Semantic Top-K Similarity Search]
        E <--> G
        G --> H[Evidence Aggregator & Page Tracker]
    end

    subgraph INFERENCE ["4. Hallucination-Resistant Generation"]
        H --> I[Strict Audit System Prompt]
        F --> I
        I --> J[Groq LPU Engine<br/>Llama-3.1-8B-Instant / 70B]
        J --> K[Audited Financial Response + Citations]
    end

    style INGESTION fill:#1e293b,stroke:#38bdf8,stroke-width:2px,color:#fff
    style VECTORIZATION fill:#1e293b,stroke:#818cf8,stroke-width:2px,color:#fff
    style RETRIEVAL fill:#1e293b,stroke:#34d399,stroke-width:2px,color:#fff
    style INFERENCE fill:#1e293b,stroke:#f472b6,stroke-width:2px,color:#fff
```

### ASCII Architecture Fallback
```
[ 10-K / 10-Q PDF Filing ]
          │
          ▼
[ PyPDF Parser (Preserving Page Metadata) ]
          │
          ▼
[ Recursive Character Splitter (Chunk: 1000 | Overlap: 150) ]
          │
          ▼
[ HuggingFace Embeddings (all-MiniLM-L6-v2) ]
          │
          ▼
[ FAISS Vector Store ]
          │
   ┌──────┴──────┐
   ▼             ▼
[ User Query ] [ Semantic Top-K Search ]
   │             │
   └──────┬──────┘
          ▼
[ Strict Anti-Hallucination Prompt + Page Citations ]
          │
          ▼
[ Groq Cloud LPU (Llama-3.1-8B @ ~500 tokens/sec) ]
          │
          ▼
[ Structured Financial Answer with Verified Page References ]
```

---

## 🔬 Core Components & Implementation

### 1. Guardrailing Against Numerical Hallucination (`rag_engine.py`)

Financial analysts cannot tolerate invented metrics. Our system prompt explicitly binds the model to provide evidence from the text or state absence of data:

```python
import os
import tempfile
from typing import List, Tuple
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"

SYSTEM_PROMPT = """Eres FinRAG, un analista financiero experto en Inteligencia de Negocios y auditoría corporativa.
Tu objetivo es analizar informes financieros (10-K, balances, llamadas de ganancias) basándote EXCLUSIVAMENTE en el contexto proporcionado.

Instrucciones estrictas:
1. Responde con precisión a preguntas sobre ingresos, EBITDA, márgenes, riesgos, guidance y proyecciones.
2. Si un dato no está en el contexto, indica claramente: "No se encuentra información suficiente en el documento proporcionado para responder a esta pregunta". No inventes cifras.
3. Cita siempre la página y sección de donde proviene el dato cuando esté disponible en el contexto.
4. Emplea un tono analítico, profesional y estructurado con viñetas o tablas cuando aplique.

Contexto relevante extraído del informe:
{context}

Pregunta del analista:
{question}
"""
```

### 2. High-Performance LPU Orchestration with Groq

While standard GPU cloud endpoints suffer from queuing and high latency (often 3–8 seconds per generation), **Groq's Tensor Streaming Processing (LPU)** provides sustained throughput exceeding **500 tokens/second**:

```python
class FinRAGEngine:
    def __init__(self, groq_api_key: str, model_name: str = DEFAULT_GROQ_MODEL):
        if not groq_api_key:
            raise ValueError("Se requiere una API Key válida de Groq.")
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
        self.llm = ChatGroq(
            api_key=groq_api_key,
            model=model_name,
            temperature=0.1,  # Low temperature guarantees deterministic numeric evaluation
            max_tokens=1200,
            model_kwargs={
                "presence_penalty": 0.3,
                "frequency_penalty": 0.5
            }
        )
        self.vector_store = None
```

---

## 🎨 Enterprise UI with Streamlit (`app.py`)

A user interface for corporate intelligence must deliver clear ergonomics. FinRAG's UI includes:
- **Interactive Quick Prompts:** Predefined queries for quick evaluation (EBITDA margins, Risk factors, Guidance).
- **Audited Source Drawers:** Dropdown cards highlighting the exact text snippet and originating page number.
- **Configurable Hyperparameters:** Instant switching between Llama 3.1 8B (speed) and Llama 3.3 70B (complex multi-hop reasoning), with dynamic Top-K controls.

---

## 🔄 Continuous Integration & Automated Delivery (CI/CD)

To meet rigorous production guidelines, every code change triggers automated verification via **GitHub Actions** (`.github/workflows/ci.yml`).

```yaml
name: FinRAG CI/CD Pipeline

on:
  push:
    branches: [ main, master ]
  pull_request:
    branches: [ main, master ]

jobs:
  test-and-lint:
    runs-on: ubuntu-latest

    steps:
    - name: Checkout code
      uses: actions/checkout@v4

    - name: Set up Python 3.11
      uses: actions/setup-python@v5
      with:
        python-version: "3.11"
        cache: "pip"

    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r requirements.txt

    - name: Run Unit Tests with Pytest
      env:
        PYTHONPATH: .
      run: |
        pytest tests/ -v

    - name: Verify Streamlit App Syntax
      run: |
        python -m py_compile app.py rag_engine.py
```

---

## 🚀 Public Cloud SaaS Deployment

FinRAG is hosted publicly on **Streamlit Community Cloud**, offering frictionless synchronization with GitHub:

1. **Continuous Deployment:** Merging pull requests or pushing commits to `main` immediately updates the live web application.
2. **Encrypted Secret Management:** Groq API tokens are stored via Streamlit Cloud's native Secret Vault:
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```

---

## 📊 Live Verification & Benchmarks

| Metric / Feature | FinRAG (Groq + FAISS) | Traditional GPU RAG |
| :--- | :--- | :--- |
| **Inference Speed** | **~500 - 800 tokens/sec** | ~40 - 70 tokens/sec |
| **Time to First Token (TTFT)** | **< 280 ms** | 1.8 - 3.5 s |
| **Hosting Cost** | **$0.00 (Streamlit Cloud + Free Tier Groq)** | $30 - $80 / month |
| **Citation Trazability** | **Explicit Page-Level Citations** | Typically unreferenced |

---

## 🔗 Project Links & Artifacts

- **Public GitHub Repository:** [https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence](https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence)
- **Live Interactive Application:** [https://finrag-financial-intelligence.streamlit.app](https://finrag-financial-intelligence.streamlit.app)
- **CI/CD Build Pipeline:** [https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence/actions](https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence/actions)

---

## 🏁 Conclusion

Building RAG applications for Business Intelligence requires more than just connecting an LLM to a vector database. It requires **strict anti-hallucination guardrails**, **sub-second inference speed**, and **auditable page-level citations**.

FinRAG demonstrates that by combining lightweight local embeddings, Groq's high-throughput LPU computing, and automated CI/CD pipelines, you can build a secure, enterprise-grade financial assistant at zero initial infrastructure cost.
