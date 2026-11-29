# 📈 FinRAG: AI-Powered Financial Document Intelligence

[![CI/CD Pipeline](https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence/actions)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://finrag-financial-intelligence.streamlit.app)

**FinRAG** es una solución avanzada de **Retrieval-Augmented Generation (RAG)** orientada a la **Inteligencia de Negocios (BI)** y auditoría corporativa. Permite analizar informes financieros complejos (reportes 10-K, 10-Q de la SEC, balances de resultados y llamadas de ganancias) con respuestas ultra-rápidas, fundamentadas y trazables a las páginas originales del documento.

---

## 🚀 Características Principales

- **Inferencia Ultra-Rápida con Groq:** Ejecución sobre procesadores LPU de Groq con modelos Llama 3.1 (8B / 70B), reduciendo la latencia de respuesta a menos de un segundo.
- **Trazabilidad y Citas Exactas:** Cada respuesta incluye las páginas y extractos exactos del PDF de donde se extrajo la información contable.
- **Mitigación de Alucinaciones:** Prompting estricto diseñado para el sector financiero que evita la invención de cifras no presentes en el documento.
- **Vector Store en Memoria:** Indexación semántica local y rápida mediante **FAISS** y embeddings de `sentence-transformers/all-MiniLM-L6-v2`.
- **Despliegue y CI/CD Automatizado:** Pipeline de pruebas con GitHub Actions y despliegue continuo en **Streamlit Community Cloud**.

---

## 🏛️ Arquitectura del Sistema

```
[ Reporte Financiero PDF ]
            │
            ▼
[ PyPDF Loader & Parser ]
            │
            ▼
[ Chunking Recursivo (1000 chars, overlap 150) ]
            │
            ▼
[ Embeddings (all-MiniLM-L6-v2) ]
            │
            ▼
[ FAISS Vector Store ]
            │
 ┌──────────┴──────────┐
 ▼                     ▼
[ Pregunta Usuario ] [ Top-K Búsqueda Semántica ]
 │                     │
 └──────────┬──────────┘
            ▼
[ Prompt Estricto + Contexto + Páginas ]
            │
            ▼
[ Groq LPU (Llama-3.1-8b-instant) ]
            │
            ▼
[ Respuesta Analítica con Cita de Fuentes ]
```

---

## 🛠️ Instalación y Ejecución Local

### 1. Clonar el repositorio
```bash
git clone https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence.git
cd finrag-financial-intelligence
```

### 2. Configurar el entorno virtual
```bash
python -m venv venv
# En Windows:
.\venv\Scripts\activate
# En Linux/macOS:
source venv/bin/activate
```

### 3. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 4. Configurar variables de entorno
Crea un archivo `.env` basado en `.env.example`:
```env
GROQ_API_KEY=gsk_tu_clave_de_groq
DEVTO_API_KEY=tu_clave_de_devto
```

### 5. Ejecutar la aplicación
```bash
streamlit run app.py
```

---

## 🧪 Pruebas Automatizadas (CI)

Para ejecutar la suite de pruebas unitarias localmente:
```bash
pytest tests/ -v
```

---

## 🚀 Publicación Automatizada del Artículo en Dev.to

Este repositorio incluye el script `publish_devto.py` para publicar el artículo técnico directamente mediante la API oficial de Dev.to:

1. **Publicar como Borrador (Draft para previsualizar):**
   ```bash
   python publish_devto.py
   ```
2. **Publicar en Vivo (Público de inmediato):**
   ```bash
   python publish_devto.py --live
   ```

---

## 📄 Licencia

Este proyecto está distribuido bajo la licencia MIT.
