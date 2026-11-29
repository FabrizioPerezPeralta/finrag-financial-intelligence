import os
import streamlit as st
from dotenv import load_dotenv
from rag_engine import FinRAGEngine, DEFAULT_GROQ_MODEL

load_dotenv()

st.set_page_config(
    page_title="FinRAG | Financial Intelligence Assistant",
    page_icon="📈",
    layout="wide"
)

# Estilos visuales
st.markdown("""
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 12px;
        border-left: 5px solid #2b5c8f;
        margin-bottom: 10px;
    }
    .source-box {
        background-color: #f1f3f5;
        border-radius: 5px;
        padding: 8px 12px;
        font-size: 0.85em;
        margin-top: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Barra lateral: Configuración
with st.sidebar:
    st.image("https://groq.com/wp-content/uploads/2024/03/PBG-mark1-color.png", width=70)
    st.title("⚡ FinRAG Settings")
    st.markdown("Asistente RAG para análisis financiero de alta velocidad impulsado por **Groq Llama-3**.")

    # Intentar obtener API Key de st.secrets (Streamlit Cloud) o de variables de entorno
    env_groq_key = os.getenv("GROQ_API_KEY", "")
    if "GROQ_API_KEY" in st.secrets:
        env_groq_key = st.secrets["GROQ_API_KEY"]

    groq_api_key = st.text_input(
        "Groq API Key",
        value=env_groq_key,
        type="password",
        help="Obtén tu API key gratuita en console.groq.com"
    )

    model_option = st.selectbox(
        "Modelo de Groq",
        ["llama-3.1-8b-instant", "llama-3.3-70b-versatile", "mixtral-8x7b-32768"],
        index=0
    )

    top_k = st.slider("Fragmentos relevantes (Top-K)", min_value=2, max_value=8, value=4)
    st.divider()
    st.markdown("### 📌 Casos de uso sugeridos:")
    st.markdown("- Reportes trimestrales 10-Q / 10-K\n- Transcripciones de Earnings Calls\n- Balances generales y Cash Flow")

# Inicialización de estado de sesión
if "engine" not in st.session_state:
    st.session_state.engine = None
if "processed" not in st.session_state:
    st.session_state.processed = False
if "messages" not in st.session_state:
    st.session_state.messages = []

# Encabezado principal
st.title("📈 FinRAG: Retrieval-Augmented Generation para Análisis Financiero")
st.markdown("Automatiza el análisis de documentos financieros corporativos con inferencia ultra-rápida y trazabilidad de fuentes.")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("1. Ingesta del Documento")
    uploaded_file = st.file_uploader("Sube un reporte financiero en PDF", type=["pdf"])

    if uploaded_file and not st.session_state.processed:
        if not groq_api_key:
            st.warning("⚠️ Por favor ingresa tu Groq API Key en la barra lateral para continuar.")
        else:
            with st.spinner("Procesando chunks y vectorizando documento..."):
                try:
                    engine = FinRAGEngine(groq_api_key=groq_api_key, model_name=model_option)
                    num_chunks = engine.process_pdf(uploaded_file)
                    st.session_state.engine = engine
                    st.session_state.processed = True
                    st.success(f"✅ ¡Documento indexado con éxito! Se generaron **{num_chunks}** fragmentos vectoriales.")
                except Exception as e:
                    st.error(f"Error procesando documento: {str(e)}")

    if st.session_state.processed:
        if st.button("🔄 Cargar otro documento"):
            st.session_state.processed = False
            st.session_state.engine = None
            st.session_state.messages = []
            st.rerun()

with col2:
    st.subheader("2. Consulta Financiera Interactiva")

    # Mostrar historial de chat
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("🔍 Ver fuentes de evidencia"):
                    for src in msg["sources"]:
                        st.markdown(f"**Página {src['page']}:** _{src['snippet']}_")

    # Entrada de pregunta
    if question := st.chat_input("Ej: ¿Cuál fue el margen operativo y el guidance de ingresos?"):
        if not st.session_state.processed or not st.session_state.engine:
            st.info("ℹ️ Primero debes subir un archivo PDF para indexarlo.")
        else:
            # Mostrar mensaje del usuario
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            # Generar respuesta
            with st.chat_message("assistant"):
                with st.spinner("Consultando índice y generando respuesta con Groq..."):
                    try:
                        answer, sources = st.session_state.engine.query(question, k=top_k)
                        st.markdown(answer)
                        if sources:
                            with st.expander("🔍 Ver fuentes de evidencia"):
                                for src in sources:
                                    st.markdown(f"**Página {src['page']}:** _{src['snippet']}_")
                        
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources
                        })
                    except Exception as e:
                        st.error(f"Error al procesar consulta: {str(e)}")
