---
title: "Building FinRAG: High-Speed Financial Intelligence with Groq, LangChain, and Streamlit"
published: false
description: "A complete guide on building, testing, and deploying an automated Retrieval-Augmented Generation (RAG) system for 10-K financial reports using Groq LPUs, Streamlit Community Cloud, and GitHub Actions."
tags: ai, python, datascience, rag
canonical_url: 
cover_image: 
---

# Building FinRAG: High-Speed Financial Intelligence with Groq, LangChain, and Streamlit

In modern corporate finance and **Business Intelligence (BI)**, decision-makers are constantly inundated with dense PDF reports: SEC filings (10-Ks, 10-Qs), audit summaries, and quarterly earnings call transcripts. Extracting concrete figures—like operating margin trends, EBITDA guidance, or supply-chain risk disclosures—often demands hours of manual search.

Generic conversational AI models fall short here: they lack specific context and are prone to **numerical hallucinations**. 

This article walks you through creating **FinRAG**, a specialized, production-ready **Retrieval-Augmented Generation (RAG)** application engineered for high-speed financial intelligence. We use **Groq's LPU inference engine**, **LangChain**, **FAISS**, and **Streamlit**, complete with automated testing and continuous deployment (CI/CD).

---

## 🏛️ System Architecture

FinRAG implements a localized semantic index connected to Groq's low-latency inference API (`llama-3.1-8b-instant`). Here is how data moves through the pipeline:

```
[ Financial PDF Report (10-K / 10-Q) ]
                 │
                 ▼
[ PyPDF Document Loader & Parser ]
                 │
                 ▼
[ Recursive Character Splitting (1000 tokens, 150 overlap) ]
                 │
                 ▼
[ HuggingFace Embeddings (all-MiniLM-L6-v2) ]
                 │
                 ▼
[ FAISS In-Memory Vector Store ]
                 │
     ┌───────────┴───────────┐
     ▼                       ▼
[ User Financial Query ]  [ Semantic Top-K Search ]
     │                       │
     └───────────┬───────────┘
                 ▼
[ Strict Audit-Grade Prompt + Context Assembly ]
                 │
                 ▼
[ Groq Cloud LPU Engine (Llama-3.1-8B-Instant) ]
                 │
                 ▼
[ Verified Financial Response + Source Page Citations ]
```

---

## 🛠️ Step 1: The RAG Engine (`rag_engine.py`)

A reliable financial RAG engine requires two crucial components:
1. **Strict, Hallucination-Resistant Prompting:** Enforcing that any absent metric triggers an explicit acknowledgment rather than an estimation.
2. **Deterministic Source Citation:** Every insight must link back to its exact document page.

Here is the core engine implementation:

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

SYSTEM_PROMPT = """You are FinRAG, an expert financial intelligence auditor.
Analyze financial reports based SOLELY on the provided context.

Strict rules:
1. Answer queries regarding revenue, EBITDA, margins, and risk disclosures precisely.
2. If the data is absent from the context, state: "Insufficient information in the provided document." Never invent figures.
3. Always cite the document page numbers from the context snippets.

Context:
{context}

Question:
{question}
"""

class FinRAGEngine:
    def __init__(self, groq_api_key: str, model_name: str = DEFAULT_GROQ_MODEL):
        if not groq_api_key:
            raise ValueError("A valid Groq API Key is required.")
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
        self.llm = ChatGroq(
            api_key=groq_api_key,
            model=model_name,
            temperature=0.1,  # Low temperature prevents numerical hallucination
            max_tokens=1500
        )
        self.vector_store = None

    def process_pdf(self, uploaded_file) -> int:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        try:
            loader = PyPDFLoader(tmp_path)
            raw_docs = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=150,
                separators=["\n\n", "\n", ".", ";", " ", ""]
            )
            splits = splitter.split_documents(raw_docs)
            self.vector_store = FAISS.from_documents(splits, self.embeddings)
            return len(splits)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def query(self, question: str, k: int = 4) -> Tuple[str, List[dict]]:
        if not self.vector_store:
            raise ValueError("No document has been indexed yet.")

        retriever = self.vector_store.as_retriever(search_kwargs={"k": k})
        docs = retriever.invoke(question)

        context_parts = []
        sources = []
        for doc in docs:
            page = doc.metadata.get("page", 0) + 1
            content = doc.page_content.strip()
            context_parts.append(f"[Page {page}]:\n{content}")
            sources.append({"page": page, "snippet": content[:200] + "..."})

        prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)
        chain = prompt | self.llm | StrOutputParser()

        response = chain.invoke({
            "context": "\n\n---\n\n".join(context_parts),
            "question": question
        })
        return response, sources
```

---

## ⚡ Step 2: The Interactive Streamlit UI (`app.py`)

Streamlit allows us to build a responsive, reactive interface without frontend overhead. Users can upload quarterly filings, adjust retrieval hyperparameters (Top-K), switch between Groq LLMs (such as Llama-3.1 8B vs. Llama-3.3 70B), and inspect verbatim evidence snippets:

```python
import streamlit as st
from rag_engine import FinRAGEngine

st.set_page_config(page_title="FinRAG | Financial Intelligence", page_icon="📈", layout="wide")

st.title("📈 FinRAG: AI-Powered Financial Document Intelligence")

# Sidebar setup and session management
with st.sidebar:
    groq_api_key = st.text_input("Groq API Key", type="password")
    model_option = st.selectbox("Groq Model", ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"])
    top_k = st.slider("Top-K Retrieved Passages", 2, 8, 4)

uploaded_file = st.file_uploader("Upload 10-K or Earnings Report (PDF)", type=["pdf"])

if uploaded_file and st.button("Process & Vectorize Document"):
    engine = FinRAGEngine(groq_api_key=groq_api_key, model_name=model_option)
    chunks = engine.process_pdf(uploaded_file)
    st.session_state["engine"] = engine
    st.success(f"Indexed successfully into {chunks} vector chunks!")

if question := st.chat_input("Ask a question (e.g., 'What are the primary operational risks?')"):
    if "engine" in st.session_state:
        answer, sources = st.session_state["engine"].query(question, k=top_k)
        st.write(answer)
        with st.expander("🔍 View Audited Sources"):
            for s in sources:
                st.markdown(f"**Page {s['page']}**: _{s['snippet']}_")
```

---

## 🔄 Step 3: CI/CD Pipeline Automation

To fulfill standard production standards, we establish automated regression and smoke testing using **GitHub Actions** (`.github/workflows/ci.yml`). Every commit triggers an isolated test runner before deployment:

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
    - uses: actions/checkout@v4
    - uses: actions/setup-python@v5
      with:
        python-version: "3.11"
        cache: "pip"
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
    - name: Run Unit Tests
      run: |
        pytest tests/ -v
```

---

## ☁️ Step 4: Public Deployment on Streamlit Community Cloud

Deploying FinRAG to the public web requires zero server configuration:

1. **Push your code to GitHub:**
   ```bash
   git init
   git add .
   git commit -m "feat: complete FinRAG implementation"
   git branch -M main
   git remote add origin https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence.git
   git push -u origin main
   ```
2. Navigate to [share.streamlit.io](https://share.streamlit.io/) and click **"New app"**.
3. Select your repository, specify `app.py` as the entry point, and click **Deploy**.
4. In your app settings under **Secrets**, add your API keys securely:
   ```toml
   GROQ_API_KEY = "gsk_your_key_here"
   ```

Any subsequent `git push` to your repository automatically triggers GitHub Actions for verification and immediately updates the live public SaaS application.

---

## 🚀 Key Takeaways & Lessons Learned

1. **Sub-second Inference Matters in Financial Analytics:** Groq LPUs achieve ~500–800 tokens/second, making the RAG loop feel instantaneous compared to standard cloud-hosted models.
2. **Context Window vs. Vector Precision:** Chunk overlap (150 tokens) prevents cutting through structured tables and multi-line financial disclosures.
3. **Guardrailing Hallucinations:** In corporate intelligence, admitting an absence of data is far superior to generating fabricated statistics.

---

### 📂 Resources
- **Public GitHub Repository:** [https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence](https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence)
- **Live Demo (Streamlit Cloud):** [https://finrag-financial-intelligence.streamlit.app](https://finrag-financial-intelligence.streamlit.app)
