import os
import sys
import requests
from dotenv import load_dotenv

load_dotenv()

DEVTO_API_URL = "https://dev.to/api/articles"

def publish_to_devto(markdown_path: str, publish_live: bool = False):
    """
    Lee un archivo Markdown y lo publica en Dev.to usando la API oficial.
    
    :param markdown_path: Ruta al archivo markdown del artículo.
    :param publish_live: Si es True, se publica de inmediato. Si es False, se sube como borrador (draft).
    """
    api_key = os.getenv("DEVTO_API_KEY")
    if not api_key:
        print("❌ Error: Variable DEVTO_API_KEY no encontrada en el entorno ni en .env")
        print("👉 Genera tu clave en: https://dev.to/settings/extensions")
        return

    if not os.path.exists(markdown_path):
        print(f"❌ Error: El archivo {markdown_path} no existe.")
        return

    with open(markdown_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Configuración de los datos del artículo para Dev.to
    payload = {
        "article": {
            "title": "Building FinRAG: Enterprise-Grade Financial Intelligence with Groq, LangChain, and Streamlit",
            "body_markdown": content,
            "published": publish_live,
            "tags": ["ai", "python", "machinelearning", "rag"],
            "series": "Business Intelligence & AI"
        }
    }

    headers = {
        "api-key": api_key,
        "Content-Type": "application/json"
    }

    print(f"🚀 Enviando artículo a Dev.to ({'PÚBLICO' if publish_live else 'BORRADOR'})...")
    response = requests.post(DEVTO_API_URL, json=payload, headers=headers)

    if response.status_code in [200, 201]:
        data = response.json()
        print("\n🎉 ¡Artículo publicado exitosamente en Dev.to!")
        print(f"🔗 URL: {data.get('url')}")
        print(f"🆔 ID: {data.get('id')}")
        print(f"📌 Estado: {'Publicado' if data.get('published') else 'Borrador (Draft)'}")
    else:
        print(f"\n❌ Error al publicar en Dev.to: HTTP {response.status_code}")
        print(response.text)

if __name__ == "__main__":
    # Por defecto publica como borrador para que puedas previsualizarlo antes de lanzar
    # Para publicar en vivo: python publish_devto.py --live
    is_live = "--live" in sys.argv
    article_file = "ARTICLE_DEVTO.md"
    publish_to_devto(article_file, publish_live=is_live)
