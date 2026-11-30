import os
import requests
from dotenv import load_dotenv

load_dotenv()

# ID de tu artículo en Dev.to (obtenido de tu publicación)
ARTICLE_ID = 5147761
DEVTO_API_URL = f"https://dev.to/api/articles/{ARTICLE_ID}"

def update_devto_article():
    api_key = os.getenv("DEVTO_API_KEY")
    if not api_key:
        print("❌ Error: Variable DEVTO_API_KEY no encontrada.")
        return

    markdown_path = "ARTICLE_DEVTO.md"
    if not os.path.exists(markdown_path):
        print(f"❌ Error: {markdown_path} no existe.")
        return

    with open(markdown_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Si el markdown tiene frontmatter con published: false, forzar a true
    if "published: false" in content:
        content = content.replace("published: false", "published: true")

    payload = {
        "article": {
            "title": "Solving Financial Hallucinations: How We Built FinRAG with Groq, LangChain, and Streamlit",
            "body_markdown": content,
            "published": True
        }
    }

    headers = {
        "api-key": api_key,
        "Content-Type": "application/json"
    }

    print(f"🔄 Actualizando artículo {ARTICLE_ID} en Dev.to (Quitando ASCII y publicando en vivo)...")
    response = requests.put(DEVTO_API_URL, json=payload, headers=headers)

    if response.status_code in [200, 201]:
        data = response.json()
        print("\n🎉 ¡Artículo actualizado exitosamente en Dev.to!")
        print(f"🔗 URL: {data.get('url')}")
        print(f"📌 Publicado en vivo: {data.get('published')}")
    else:
        print(f"\n❌ Error al actualizar: HTTP {response.status_code}")
        print(response.text)

if __name__ == "__main__":
    update_devto_article()
