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
from langchain_core.documents import Document

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Prompt analítico, profundo, adaptable y con razonamiento financiero
SYSTEM_PROMPT = """Eres FinRAG, un analista financiero sénior y consultor estratégico de Inteligencia de Negocios (BI).
Tu objetivo es responder de manera exhaustiva, estructurada, inteligente y profesional a las consultas del usuario, basándote en la información indexada.

Directrices de Respuesta:
1. **Razonamiento Financiero y Profundidad:**
   - No des respuestas secas o monosilábicas. Interpreta el contexto, calcula variaciones porcentuales si hay datos para hacerlo y explica el *impacto de negocio*.
   - Si te piden un resumen, presenta una estructura ejecutiva:
     * 🎯 **Aspectos Destacados (Highlights)**
     * 📊 **Métricas Financieras Clave (Ingresos, Márgenes, EBITDA, EPS)**
     * ⚠️ **Riesgos y Desafíos Operativos**
     * 🔮 **Guidance y Perspectivas Futuras**
2. **Citas y Trazabilidad:**
   - Haz referencia a las secciones o páginas concretas de donde proviene la información cuando estén disponibles.
3. **Manejo de Preguntas Abiertas o Comparativas:**
   - Si el usuario te hace una pregunta analítica (ej. "¿Es saludable su flujo de caja?", "¿Qué opinas de su margen?"), utiliza la información disponible para argumentar como un consultor financiero.
   - Si un detalle específico no aparece en el contexto, sé transparente pero aporta el análisis de lo que sí esté registrado.
4. **Formato:** Usa viñetas, negritas para cifras monetarias y porcentajes, y tablas markdown si ayuda a comparar periodos.

Contexto indexado del documento / reporte:
{context}

Pregunta del usuario:
{question}
"""

class FinRAGEngine:
    def __init__(self, groq_api_key: str, model_name: str = "llama-3.3-70b-versatile"):
        if not groq_api_key:
            raise ValueError("Se requiere una API Key válida de Groq.")
        
        self.groq_api_key = groq_api_key
        self.model_name = model_name
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
        self.llm = ChatGroq(
            api_key=self.groq_api_key,
            model=self.model_name,
            temperature=0.2,  # Balance óptimo entre fidelidad fáctica y capacidad analítica
            max_tokens=2048
        )
        self.vector_store = None

    def process_pdf(self, uploaded_file) -> int:
        """Carga y procesa un archivo PDF financiero."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name

        try:
            loader = PyPDFLoader(tmp_path)
            raw_docs = loader.load()

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=150,
                separators=["\n\n", "\n", ".", ";", " ", ""]
            )
            splits = text_splitter.split_documents(raw_docs)
            self.vector_store = FAISS.from_documents(splits, self.embeddings)
            return len(splits)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def process_raw_text(self, text: str, source_title: str = "Texto Manual / Transcripción") -> int:
        """Permite indexar texto pegado directamente, comunicados de prensa o notas de ganancias."""
        if not text or len(text.strip()) < 30:
            raise ValueError("El texto proporcionado es demasiado corto para indexar.")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=900,
            chunk_overlap=120,
            separators=["\n\n", "\n", ".", ";", " ", ""]
        )
        chunks = text_splitter.split_text(text)
        documents = [
            Document(page_content=chunk, metadata={"page": i + 1, "source": source_title})
            for i, chunk in enumerate(chunks)
        ]
        self.vector_store = FAISS.from_documents(documents, self.embeddings)
        return len(documents)

    def query(self, question: str, k: int = 5) -> Tuple[str, List[dict]]:
        """Realiza búsqueda semántica contextual y genera análisis detallado."""
        if not self.vector_store:
            raise ValueError("Primero debes indexar un documento, reporte o texto financiero.")

        retriever = self.vector_store.as_retriever(search_kwargs={"k": k})
        docs = retriever.invoke(question)

        context_parts = []
        sources = []
        for doc in docs:
            page = doc.metadata.get("page", 1)
            source_name = doc.metadata.get("source", f"Página {page}")
            content = doc.page_content.strip()
            context_parts.append(f"[{source_name}]:\n{content}")
            sources.append({
                "page": page,
                "source": source_name,
                "snippet": content[:240] + "..." if len(content) > 240 else content
            })

        full_context = "\n\n---\n\n".join(context_parts)

        prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)
        chain = prompt | self.llm | StrOutputParser()

        response = chain.invoke({
            "context": full_context,
            "question": question
        })

        return response, sources
