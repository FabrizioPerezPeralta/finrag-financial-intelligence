import os
import streamlit as st
from dotenv import load_dotenv
from rag_engine import FinRAGEngine

load_dotenv()

# Configuración de página
st.set_page_config(
    page_title="FinRAG | Financial Intelligence Platform",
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

    .hero-container {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        padding: 2.2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.8rem;
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.1);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .hero-title {
        font-size: 2.3rem;
        font-weight: 700;
        margin-bottom: 0.5rem;
        background: linear-gradient(90deg, #38bdf8 0%, #818cf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #94a3b8;
        max-width: 850px;
        line-height: 1.6;
    }

    .metric-badge-container {
        display: flex;
        gap: 10px;
        margin-top: 15px;
        flex-wrap: wrap;
    }
    .metric-badge {
        background: rgba(255, 255, 255, 0.06);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 8px;
        padding: 5px 12px;
        font-size: 0.82rem;
        color: #e2e8f0;
    }

    .audit-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #3b82f6;
        border-radius: 8px;
        padding: 10px 14px;
        margin-top: 8px;
        font-size: 0.88rem;
    }
    .audit-page {
        font-weight: 600;
        color: #1e40af;
        margin-bottom: 3px;
    }
    .audit-snippet {
        color: #475569;
        font-style: italic;
    }

    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- BARRA LATERAL (SETTINGS) -----------------
with st.sidebar:
    st.markdown("### ⚡ **FinRAG Control Center**")
    st.caption("Motor RAG analítico con aceleración LPU de Groq")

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

    # Detección dinámica de modelos desde la API de Groq
    available_models = []
    if groq_api_key:
        try:
            from groq import Groq
            client = Groq(api_key=groq_api_key)
            models_data = client.models.list()
            for m in models_data.data:
                mid = m.id.lower()
                if not any(k in mid for k in ["whisper", "guard", "safetensors", "embed"]):
                    available_models.append(m.id)
            available_models = sorted(list(set(available_models)))
        except Exception:
            pass

    if not available_models:
        available_models = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]

    model_option = st.selectbox(
        "Modelo LLM (Groq)",
        available_models,
        index=0,
        help="Selecciona el modelo activo en tu cuenta de Groq."
    )

    top_k = st.slider("Fragmentos Contextuales (Top-K)", min_value=2, max_value=6, value=4)

    st.markdown("---")
    st.markdown("#### 🌐 **Enlaces del Proyecto**")
    st.markdown("""
    - [📦 Repositorio GitHub](https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence)
    - [📝 Artículo Técnico en Dev.to](https://dev.to/fabrizioperezperalta/building-finrag-production-financial-intelligence-with-groq-langchain-and-streamlit-40ha)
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
        Plataforma inteligente de <b>Retrieval-Augmented Generation</b> para análisis financiero avanzado. Extrae, compara y analiza métricas contables, márgenes y riesgos a partir de PDFs, reportes corporativos o texto directo.
    </div>
    <div class="metric-badge-container">
        <span class="metric-badge">⚡ Inferencia LPU Groq</span>
        <span class="metric-badge">🔍 FAISS Semantic Search</span>
        <span class="metric-badge">📑 Ingesta Multi-Fuente (PDF / Texto)</span>
        <span class="metric-badge">🧠 Razonamiento Financiero Profundo</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ----------------- LAYOUT PRINCIPAL -----------------
col_input, col_chat = st.columns([1, 2], gap="large")

with col_input:
    st.markdown("### 📥 **1. Ingesta de Información Financiera**")
    
    # Pestañas para máxima flexibilidad (PDF, Texto Directo, Casos Precargados)
    tab_pdf, tab_text, tab_samples = st.tabs(["📄 Archivo PDF", "✍️ Pegar Texto / Reporte", "🚀 Reportes de Ejemplo"])

    # Pestaña 1: Subir PDF
    with tab_pdf:
        st.caption("Carga un estado financiero oficial en PDF (10-K, 10-Q, balance).")
        uploaded_file = st.file_uploader("Selecciona un archivo PDF", type=["pdf"], key="pdf_uploader")
        if uploaded_file and st.button("Indexar PDF", key="btn_pdf", use_container_width=True):
            if not groq_api_key:
                st.error("⚠️ Configura tu Groq API Key en la barra lateral.")
            else:
                with st.spinner("Extrayendo y vectorizando PDF..."):
                    try:
                        engine = FinRAGEngine(groq_api_key=groq_api_key, model_name=model_option)
                        chunks = engine.process_pdf(uploaded_file)
                        st.session_state.engine = engine
                        st.session_state.processed = True
                        st.session_state.doc_name = uploaded_file.name
                        st.session_state.num_chunks = chunks
                        st.success(f"✅ ¡{chunks} fragmentos indexados con éxito!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error indexando PDF: {str(e)}")

    # Pestaña 2: Pegar Texto o Comunicado Directo (Mucho más práctico)
    with tab_text:
        st.caption("Pega directamente el comunicado de prensa, notas de resultados o fragmento financiero.")
        raw_text_input = st.text_area(
            "Texto del reporte / ganancias:",
            height=200,
            placeholder="Pega aquí el informe de ganancias, tabla de ingresos, noticias corporativas...",
            key="raw_text_input"
        )
        doc_title = st.text_input("Título / Empresa:", value="Comunicado de Resultados", key="raw_doc_title")
        
        if st.button("Indexar Texto Directo", key="btn_raw_text", use_container_width=True):
            if not groq_api_key:
                st.error("⚠️ Configura tu Groq API Key en la barra lateral.")
            elif len(raw_text_input.strip()) < 40:
                st.warning("⚠️ Ingresa un texto financiero de al menos 40 caracteres.")
            else:
                with st.spinner("Indexando texto en el espacio vectorial..."):
                    try:
                        engine = FinRAGEngine(groq_api_key=groq_api_key, model_name=model_option)
                        chunks = engine.process_raw_text(raw_text_input, source_title=doc_title)
                        st.session_state.engine = engine
                        st.session_state.processed = True
                        st.session_state.doc_name = doc_title
                        st.session_state.num_chunks = chunks
                        st.success(f"✅ ¡Texto indexado con éxito ({chunks} fragmentos)!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Error indexando texto: {str(e)}")

    # Pestaña 3: Cargar Caso de Ejemplo de 1 Clic
    with tab_samples:
        st.caption("Carga instantáneamente un caso real sin tener que buscar archivos.")
        sample_choice = st.selectbox(
            "Selecciona un caso corporativo:",
            [
                "TechCorp Inc. (Reporte 10-K Anual 2025)",
                "Apex Retail Corp. (Llamada de Ganancias Q3 2025)"
            ]
        )
        if st.button("Cargar Caso Seleccionado", key="btn_sample", use_container_width=True):
            if not groq_api_key:
                st.error("⚠️ Configura tu Groq API Key en la barra lateral.")
            else:
                sample_file_map = {
                    "TechCorp Inc. (Reporte 10-K Anual 2025)": os.path.join("sample_reports", "TechCorp_Annual_Report_2025.pdf"),
                    "Apex Retail Corp. (Llamada de Ganancias Q3 2025)": os.path.join("sample_reports", "Apex_Retail_Q3_Earnings_Call.pdf")
                }
                sample_path = sample_file_map.get(sample_choice)
                if os.path.exists(sample_path):
                    with open(sample_path, "rb") as f:
                        from io import BytesIO
                        fake_file = BytesIO(f.read())
                        fake_file.name = os.path.basename(sample_path)
                        with st.spinner("Cargando reporte de prueba..."):
                            engine = FinRAGEngine(groq_api_key=groq_api_key, model_name=model_option)
                            chunks = engine.process_pdf(fake_file)
                            st.session_state.engine = engine
                            st.session_state.processed = True
                            st.session_state.doc_name = fake_file.name
                            st.session_state.num_chunks = chunks
                            st.success(f"✅ ¡Caso de prueba '{fake_file.name}' cargado!")
                            st.rerun()
                else:
                    st.error("El archivo de ejemplo no fue encontrado en sample_reports/")

    # Estado del documento activo
    if st.session_state.processed:
        st.markdown("---")
        st.success(f"📌 **Documento Activo:** `{st.session_state.doc_name}` ({st.session_state.num_chunks} chunks)")
        
        st.markdown("#### 💡 **Consultas Analíticas Rápidas:**")
        suggestions = [
            "Dame un análisis ejecutivo completo y estructurado",
            "¿Cuáles son los márgenes de rentabilidad y cómo se comparan?",
            "¿Cuáles son las mayores amenazas o riesgos operativos?",
            "¿Qué proyecciones o guidance se esperan para el futuro?"
        ]
        for s in suggestions:
            if st.button(f"🔎 {s}", key=f"sug_{s}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": s})
                with col_chat:
                    with st.chat_message("user"):
                        st.markdown(s)
                    with st.chat_message("assistant"):
                        with st.spinner("Realizando análisis financiero profundo con Groq..."):
                            ans, src = st.session_state.engine.query(s, k=top_k)
                            st.markdown(ans)
                            if src:
                                with st.expander("🔍 Fuentes y Evidencias Auditadas"):
                                    for item in src:
                                        st.markdown(f"**{item.get('source', 'Página ' + str(item.get('page')))}:** _{item['snippet']}_")
                            st.session_state.messages.append({"role": "assistant", "content": ans, "sources": src})
                st.rerun()

        if st.button("🗑️ Limpiar / Cambiar documento", use_container_width=True):
            st.session_state.processed = False
            st.session_state.engine = None
            st.session_state.messages = []
            st.session_state.doc_name = ""
            st.session_state.num_chunks = 0
            st.rerun()

with col_chat:
    st.markdown("### 💬 **2. Asistente Analítico Inteligente**")

    chat_container = st.container()

    with chat_container:
        if not st.session_state.messages:
            st.info("👋 **Bienvenido.** Puedes hacer preguntas libres sobre finanzas, pedir resúmenes ejecutivos, calcular márgenes o contrastar riesgos una vez indexada la información a la izquierda.")

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if "sources" in msg and msg["sources"]:
                    with st.expander("🔍 Fuentes Auditadas (Citas del Documento)"):
                        for s in msg["sources"]:
                            st.markdown(f"""
                            <div class="audit-card">
                                <div class="audit-page">📄 {s.get('source', 'Página ' + str(s.get('page')))}</div>
                                <div class="audit-snippet">"{s['snippet']}"</div>
                            </div>
                            """, unsafe_allow_html=True)

    if query := st.chat_input("Escribe tu pregunta o solicitud analítica (Ej: 'Hazme un análisis FODA financiero de estos datos')"):
        if not st.session_state.processed or not st.session_state.engine:
            st.warning("⚠️ Primero indexa información usando las pestañas de la izquierda.")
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
                            with st.expander("🔍 Fuentes Auditadas (Citas del Documento)"):
                                for s in sources:
                                    st.markdown(f"""
                                    <div class="audit-card">
                                        <div class="audit-page">📄 {s.get('source', 'Página ' + str(s.get('page')))}</div>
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
