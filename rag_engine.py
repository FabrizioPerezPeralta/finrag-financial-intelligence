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

# Modelo de embeddings eficiente y ligero para CPU / Streamlit Cloud
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """Eres FinRAG, un analista financiero experto en Inteligencia de Negocios y auditoría corporativa.
Tu objetivo es analizar informes financieros (10-K, balances, llamadas de ganancias/earnings calls) basándote EXCLUSIVAMENTE en el contexto proporcionado.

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

class FinRAGEngine:
    def __init__(self, groq_api_key: str, model_name: str = DEFAULT_GROQ_MODEL):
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
            temperature=0.1,  # Temperatura baja para evitar alucinaciones en datos numéricos
            max_tokens=1500
        )
        self.vector_store = None

    def process_pdf(self, uploaded_file) -> int:
        """Carga y procesa un archivo PDF financiero, creando el índice vectorial."""
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name

        try:
            loader = PyPDFLoader(tmp_path)
            raw_docs = loader.load()

            # Chunking optimizado para preservar oraciones completas y tablas financieras
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=150,
                separators=["\n\n", "\n", ".", ";", " ", ""]
            )
            splits = text_splitter.split_documents(raw_docs)

            # Generación del índice vectorial con FAISS
            self.vector_store = FAISS.from_documents(splits, self.embeddings)
            return len(splits)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def query(self, question: str, k: int = 4) -> Tuple[str, List[dict]]:
        """Realiza la búsqueda semántica y genera la respuesta mediante Groq."""
        if not self.vector_store:
            raise ValueError("Primero debes cargar y procesar un reporte financiero.")

        # Recuperar los chunks más relevantes
        retriever = self.vector_store.as_retriever(search_kwargs={"k": k})
        docs = retriever.invoke(question)

        # Formatear contexto con número de página
        context_parts = []
        sources = []
        for doc in docs:
            page = doc.metadata.get("page", 0) + 1
            content = doc.page_content.strip()
            context_parts.append(f"[Página {page}]:\n{content}")
            sources.append({
                "page": page,
                "snippet": content[:200] + "..." if len(content) > 200 else content
            })

        full_context = "\n\n---\n\n".join(context_parts)

        prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)
        chain = prompt | self.llm | StrOutputParser()

        response = chain.invoke({
            "context": full_context,
            "question": question
        })

        return response, sources
