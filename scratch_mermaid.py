import base64
import json

mermaid_code = """graph TD
    subgraph INGESTION ["1. Ingestion Pipeline"]
        A1["10-K / 10-Q PDF Filings"] --> B1["PyPDF Structural Parser"]
        A2["Press Releases / Transcripts"] --> B2["Text Normalizer"]
        A3["Benchmark Cases"] --> B1
        B1 --> C["Recursive Text Splitter (1000 Chunks / 150 Overlap)"]
        B2 --> C
    end

    subgraph VECTOR_SPACE ["2. Vector Embeddings"]
        C --> D["Sentence-Transformers (all-MiniLM-L6-v2)"]
        D --> E[("FAISS CPU Vector Index")]
    end

    subgraph RETRIEVAL ["3. Auditable Retrieval"]
        F["Analyst Query"] --> G["Cosine Similarity Search (Top-K: 4 to 6)"]
        E <--> G
        G --> H["Evidence Assembler + Page Metadata"]
    end

    subgraph INFERENCE ["4. LPU Inference & Guardrails"]
        H --> I["Audit-Grade System Prompt"]
        F --> I
        I --> J["Groq LPU (Llama-3.3-70B-Versatile)"]
        J --> K["Financial Briefing + Verbatim Page Citations"]
    end"""

graphbytes = mermaid_code.encode("utf8")
base64_bytes = base64.b64encode(graphbytes)
base64_string = base64_bytes.decode("ascii")
mermaid_url = f"https://mermaid.ink/img/{base64_string}"
print("URL:", mermaid_url)
