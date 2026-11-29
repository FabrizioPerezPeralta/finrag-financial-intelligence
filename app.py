import os
import streamlit as st
from dotenv import load_dotenv
from rag_engine import FinRAGEngine, DEFAULT_GROQ_MODEL

load_dotenv()

# Configuración de página
st.set_page_config(
    page_title="FinRAG | Enterprise Financial Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inyección de estilos CSS modernos y profesionales
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Estilo del Header principal */
    .hero-container {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        padding: 2.2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.1), 0 8px 10px -6px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-title {
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        background: linear-gradient(90deg, #38bdf8 0%, #818cf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #94a3b8;
        max-width: 800px;
        line-height: 1.6;
    }

    /* Tarjetas de Métricas Rápidas */
    .metric-badge-container {
        display: flex;
        gap: 12px;
        margin-top: 15px;
        flex-wrap: wrap;
    }
    .metric-badge {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 8px;
        padding: 6px 14px;
        font-size: 0.85rem;
        color: #e2e8f0;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }

    /* Tarjetas de Fuentes Auditadas */
    .audit-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #3b82f6;
        border-radius: 8px;
        padding: 12px 16px;
        margin-top: 10px;
        font-size: 0.9rem;
    }
    .audit-page {
        font-weight: 600;
        color: #1e40af;
        margin-bottom: 4px;
    }
    .audit-snippet {
        color: #475569;
        font-style: italic;
    }

    /* Botones y Selectores */
    .stButton>button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    .stButton>button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.25);
    }
</style>
""", unsafe_allow_html=True)

# ----------------- BARRA LATERAL (SETTINGS) -----------------
with st.sidebar:
    st.markdown("### ⚡ **FinRAG Control Center**")
    st.caption("Arquitectura RAG acelerada por LPU de Groq")

    # Obtención de credenciales con fallback
    env_groq_key = os.getenv("GROQ_API_KEY", "")
    if "GROQ_API_KEY" in st.secrets:
        env_groq_key = st.secrets["GROQ_API_KEY"]

    groq_api_key = st.text_input(
        "Groq Console API Key",
        value=env_groq_key,
        type="password",
        help="Obtén tu API key gratuita en https://console.groq.com"
    )

    st.markdown("---")
    st.markdown("#### ⚙️ **Parámetros del Motor**")
    
    # Auto-detección dinámica de modelos accesibles con la API Key del usuario
    available_models = ["llama3-8b-8192", "llama3-70b-8192"]
    if groq_api_key:
        try:
            from groq import Groq
            client = Groq(api_key=groq_api_key)
            models_data = client.models.list()
            chat_models = [
                m.id for m in models_data.data 
                if any(x in m.id for x in ["llama", "mixtral", "gemma"]) 
                and not any(y in m.id for y in ["whisper", "guard", "vision"])
            ]
            if chat_models:
                available_models = sorted(chat_models)
        except Exception:
            pass

    # Asegurar que llama3-8b-8192 esté presente
    if "llama3-8b-8192" not in available_models:
        available_models.insert(0, "llama3-8b-8192")

    default_idx = available_models.index("llama3-8b-8192") if "llama3-8b-8192" in available_models else 0

    model_option = st.selectbox(
        "Modelo LLM (Groq)",
        available_models,
        index=default_idx,
        help="Modelos disponibles directamente en tu cuenta de Groq."
    )

    top_k = st.slider(
        "Fragmentos Contextuales (Top-K)",
        min_value=2,
        max_value=8,
        value=4,
        help="Número de fragmentos semánticamente más relevantes recuperados de FAISS."
    )

    temperature = st.slider(
        "Temperatura (Creatividad vs Precisión)",
        min_value=0.0,
        max_value=0.5,
        value=0.1,
        step=0.05,
        help="Mantener baja (0.0 - 0.1) para evitar alucinaciones en datos numéricos contables."
    )

    st.markdown("---")
    st.markdown("#### 🌐 **Enlaces del Proyecto**")
    st.markdown("""
    - [📦 Repositorio GitHub](https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence)
    - [📝 Artículo Técnico](https://dev.to)
    - [⚡ Powered by Groq](https://groq.com)
    """)

# Inicializar estados de sesión
if "engine" not in st.session_state:
    st.session_state.engine = None
if "processed" not in st.session_state:
    st.session_state.processed = False
if "doc_name" not in st.session_state:
    st.session_state.doc_name = ""
if "num_chunks" not in st.session_state:
    st.session_state.num_chunks = 0
if "messages" not in st.session_state:
    st.session_state.messages = []

# ----------------- HERO HEADER -----------------
st.markdown("""
<div class="hero-container">
    <div class="hero-title">📈 FinRAG Intelligence Platform</div>
    <div class="hero-subtitle">
        Plataforma analítica corporativa de <b>Retrieval-Augmented Generation</b> para auditoría contable, balances de resultados y reportes trimestrales (10-K / 10-Q) con citas trazables a prueba de alucinaciones.
    </div>
    <div class="metric-badge-container">
        <span class="metric-badge">⚡ Inferencia LPU Groq (~500 tokens/s)</span>
        <span class="metric-badge">🔍 Índice Vectorial FAISS CPU</span>
        <span class="metric-badge">🛡️ Citas Auditadas por Página</span>
        <span class="metric-badge">🚀 Despliegue CI/CD Streamlit</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ----------------- LAYOUT PRINCIPAL -----------------
col_upload, col_chat = st.columns([1, 2], gap="large")

with col_upload:
    st.markdown("### 📄 **1. Ingesta del Reporte**")
    st.write("Sube el estado financiero o reporte corporativo en formato PDF para indexar su contenido vectorial.")

    uploaded_file = st.file_uploader("Arrastra o selecciona un archivo PDF", type=["pdf"])

    if uploaded_file and not st.session_state.processed:
        if not groq_api_key:
            st.error("⚠️ Configura tu **Groq API Key** en la barra lateral para procesar el documento.")
        else:
            with st.status("⚙️ Procesando documento contable...", expanded=True) as status:
                st.write("📖 Extrayendo texto y metadatos de páginas...")
                try:
                    engine = FinRAGEngine(groq_api_key=groq_api_key, model_name=model_option)
                    num_chunks = engine.process_pdf(uploaded_file)
                    st.session_state.engine = engine
                    st.session_state.processed = True
                    st.session_state.doc_name = uploaded_file.name
                    st.session_state.num_chunks = num_chunks
                    status.update(label="✅ Indexación Completada con Éxito", state="complete", expanded=False)
                except Exception as e:
                    status.update(label="❌ Error durante la indexación", state="error")
                    st.error(f"Detalle del error: {str(e)}")

    if st.session_state.processed:
        st.success(f"**Documento Activo:** `{st.session_state.doc_name}`")
        st.info(f"📊 **Fragmentos Vectorizados:** {st.session_state.num_chunks} chunks")
        
        st.markdown("#### 💡 **Consultas Sugeridas:**")
        suggestions = [
            "¿Cuál fue el margen operativo y EBITDA reportado?",
            "¿Cuáles son los principales factores de riesgo financiero?",
            "¿Qué proyecciones o guidance se mencionan para el próximo periodo?",
            "Resumen del flujo de caja libre (Free Cash Flow)"
        ]
        for s in suggestions:
            if st.button(f"💬 {s}", key=f"sug_{s}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": s})
                with col_chat:
                    with st.chat_message("user"):
                        st.markdown(s)
                    with st.chat_message("assistant"):
                        with st.spinner("Consultando índice semántico y analizando con Groq..."):
                            ans, src = st.session_state.engine.query(s, k=top_k)
                            st.markdown(ans)
                            if src:
                                with st.expander("🔍 Ver Fuentes Auditadas"):
                                    for item in src:
                                        st.markdown(f"**Página {item['page']}:** _{item['snippet']}_")
                            st.session_state.messages.append({"role": "assistant", "content": ans, "sources": src})
                st.rerun()

        if st.button("🔄 Cargar un nuevo informe", use_container_width=True):
            st.session_state.processed = False
            st.session_state.engine = None
            st.session_state.messages = []
            st.session_state.doc_name = ""
            st.session_state.num_chunks = 0
            st.rerun()

with col_chat:
    st.markdown("### 💬 **2. Asistente Analítico Interactivo**")

    # Contenedor con mensajes previos
    chat_container = st.container()

    with chat_container:
        if not st.session_state.messages:
            st.caption("Esperando consultas... Carga un informe PDF a la izquierda o haz una pregunta sobre el reporte activo.")

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if "sources" in msg and msg["sources"]:
                    with st.expander("🔍 Fuentes Auditadas (Citas)"):
                        for s in msg["sources"]:
                            st.markdown(f"""
                            <div class="audit-card">
                                <div class="audit-page">📄 Página {s['page']}</div>
                                <div class="audit-snippet">"{s['snippet']}"</div>
                            </div>
                            """, unsafe_allow_html=True)

    # Input del chat
    if query := st.chat_input("Escribe tu pregunta analítica (Ej: Ingresos totales, Capex, riesgos...)"):
        if not st.session_state.processed or not st.session_state.engine:
            st.warning("⚠️ Primero sube un archivo PDF para indexarlo.")
        else:
            st.session_state.messages.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):
                with st.spinner("Analizando con Groq LPU..."):
                    try:
                        answer, sources = st.session_state.engine.query(query, k=top_k)
                        st.markdown(answer)
                        if sources:
                            with st.expander("🔍 Fuentes Auditadas (Citas)"):
                                for s in sources:
                                    st.markdown(f"""
                                    <div class="audit-card">
                                        <div class="audit-page">📄 Página {s['page']}</div>
                                        <div class="audit-snippet">"{s['snippet']}"</div>
                                    </div>
                                    """, unsafe_allow_html=True)
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources
                        })
                    except Exception as e:
                        st.error(f"Error procesando la consulta: {str(e)}")
