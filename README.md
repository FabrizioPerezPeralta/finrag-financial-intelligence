# 📈 FinRAG: Enterprise-Grade Financial Intelligence

<div align="center">

[![CI/CD Pipeline](https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence/actions)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://finrag-financial-intelligence.streamlit.app)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Groq LPU](https://img.shields.io/badge/Powered%20By-Groq%20LPU-orange.svg)](https://groq.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

**Plataforma de Retrieval-Augmented Generation (RAG) acelerada por LPU de Groq y diseñada para auditoría financiera, balances de resultados y reportes corporativos (10-K / 10-Q).**

[🌐 Probar Demo en Vivo](https://finrag-financial-intelligence.streamlit.app) • [📖 Leer Artículo en Dev.to](https://dev.to/fabrizioperezperalta/building-finrag-production-financial-intelligence-with-groq-langchain-and-streamlit-40ha) • [🐞 Reportar Bug](https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence/issues)

</div>

---

## 📌 Visión General del Proyecto

En el ámbito de la **Inteligencia de Negocios (BI)** y el análisis corporativo, los reportes financieros presentados ante entes reguladores (como los formularios 10-K y 10-Q de la SEC) contienen cientos de páginas densas. Extraer métricas clave (márgenes EBITDA, CapEx, riesgos regulatorios, proyecciones de flujo de caja) manualmente representa una carga operativa significativa.

**FinRAG** soluciona este problema combinando:
1. **Inferencia Ultra-Rápida:** Procesadores LPU de **Groq** con modelos Llama 3.1 / 3.3 (~500 tokens/segundo).
2. **Mitigación Estricta de Alucinaciones:** Prompting auditado que previene invención de cifras numéricas inexistentes en los balances.
3. **Trazabilidad y Auditoría:** Cada respuesta incluye la página y extracto exacto del documento de origen.
4. **Despliegue Continuo (CI/CD):** Pruebas automatizadas en GitHub Actions y sincronización en tiempo real con **Streamlit Community Cloud**.

---

## 🏛️ Arquitectura del Sistema

```mermaid
flowchart LR
    A[📄 Reporte PDF<br/>10-K / 10-Q] --> B[PyPDF Loader]
    B --> C[Recursive Splitter<br/>1000 Chunks / 150 Overlap]
    C --> D[Embeddings<br/>all-MiniLM-L6-v2]
    D --> E[(FAISS Vector Store<br/>In-Memory CPU)]
    
    F[👤 Analista Financiero] --> G[Pregunta Analítica]
    G --> H[Búsqueda Semántica Top-K]
    E <--> H
    H --> I[Ensamblador de Contexto & Citas]
    
    I --> J[Prompting Auditor Estricto]
    J --> K[⚡ Groq LPU Engine<br/>Llama-3.1-8b-instant]
    K --> L[📊 Respuesta Estructurada<br/>+ Citas de Página Auditadas]
```

---

## ⚡ Comparativa de Rendimiento

| Dimensión | FinRAG (Groq + FAISS) | Enfoque RAG Tradicional (GPU Cloud) |
| :--- | :--- | :--- |
| **Velocidad de Inferencia** | **~500 - 800 tokens/s** | ~40 - 70 tokens/s |
| **Tiempo al Primer Token (TTFT)** | **< 280 ms** | 2.0 - 4.5 segundos |
| **Costo de Infraestructura** | **$0.00 (Streamlit Cloud + Free Tier Groq)** | $30 - $70 mensuales |
| **Trazabilidad de Citas** | **Explícita por Página y Fragmento** | Generalmente opaca o inexistente |

---

## 🛠️ Tecnologías Empleadas

- **Lenguaje:** Python 3.11+
- **Motor LLM:** Groq Cloud API (`llama-3.1-8b-instant`, `llama-3.3-70b-versatile`)
- **Orquestación RAG:** LangChain & LangChain Community
- **Modelo de Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
- **Base de Datos Vectorial:** FAISS (Facebook AI Similarity Search - CPU)
- **Frontend / SaaS:** Streamlit
- **Automatización CI/CD:** GitHub Actions (`ci.yml`)

---

## 🚀 Instalación y Puesta en Marcha Local

### 1. Clonar el repositorio
```bash
git clone https://github.com/FabrizioPerezPeralta/finrag-financial-intelligence.git
cd finrag-financial-intelligence
```

### 2. Crear y activar entorno virtual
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
Crea tu archivo `.env` a partir de `.env.example`:
```bash
cp .env.example .env
```
Y añade tus credenciales:
```env
GROQ_API_KEY=gsk_tu_clave_de_groq
DEVTO_API_KEY=tu_clave_de_devto
```

### 5. Iniciar la aplicación Streamlit
```bash
streamlit run app.py
```

---

## 🧪 Pruebas Automatizadas (CI)

El proyecto incluye pruebas unitarias que verifican la integridad del motor y su configuración:
```bash
pytest tests/ -v
```

---

## 📝 Publicación Automatizada del Artículo en Dev.to

El repositorio incluye el script `publish_devto.py` para interactuar con la API oficial de Dev.to:

* **Subir como Borrador (Recomendado para revisión previa):**
  ```bash
  python publish_devto.py
  ```
* **Publicar en Vivo Inmediatamente:**
  ```bash
  python publish_devto.py --live
  ```

---

## 👤 Autor

* **Fabrizio Pérez Peralta**  
  * *Inteligencia de Negocios - Unidad III*  
  * Repositorio: [@FabrizioPerezPeralta](https://github.com/FabrizioPerezPeralta)

---

## 📄 Licencia

Este proyecto está bajo la Licencia [MIT](LICENSE).
