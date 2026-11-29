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

# Prompt profesional, conciso y blindado contra bucles de repetición
SYSTEM_PROMPT = """Eres FinRAG, un consultor financiero de Inteligencia de Negocios.
Tu labor es responder de forma clara, directa, analítica y sin redundancias, basándote ÚNICAMENTE en el contexto proporcionado.

REGLAS ESTRICTAS DE GENERACIÓN:
1. IDIOMA Y TERMINOLOGÍA:
   - Responde en español profesional.
   - TRADUCCIÓN CORRECTA: "Revenue" significa "Ingresos" o "Facturación" (NUNCA traduzcas 'revenue' como 'revista').
   - NUNCA inventes nombres de empresas ajenas (si el documento habla de TechCorp, habla de TechCorp, no de Intel ni de otras empresas).
2. ANTI-REPETICIÓN Y CONCISIÓN:
   - Prohibido repetir la misma frase o párrafo varias veces. Una vez explicado un punto, avanza al siguiente.
   - No des rodeos ni introducciones largas ("Hola, bienvenido..."). Ve directo al análisis.
3. ESTRUCTURA DE RESPUESTA:
   - Responde exactamente lo que el usuario pide (ej. si pide análisis de factibilidad, analiza la viabilidad financiera en base a los números del informe).
   - Utiliza viñetas concisas y destaca números reales en **negrita**.
   - Cita la fuente o página cuando aplique.
   - Si un dato o metodología (ej. "Marco Polo") requiere conceptos teóricos, aplícalos de forma breve y fundamentada en las cifras del texto.

Contexto indexado:
{context}

Pregunta del analista:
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
            temperature=0.1,  # Reducir temperatura para evitar alucinaciones
            max_tokens=1200,   # Límite controlado para evitar respuestas kilométricas
            model_kwargs={
                "presence_penalty": 0.3,   # Penalizar repetición de temas
                "frequency_penalty": 0.5   # Evitar bucles de palabras y frases idénticas
            }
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
