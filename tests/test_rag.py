import pytest

def test_system_prompt_structure():
    # Validar que el prompt contenga las variables obligatorias
    with open("rag_engine.py", "r", encoding="utf-8") as f:
        content = f.read()
    assert "{context}" in content
    assert "{question}" in content
    assert "FinRAG" in content

def test_requirements_file_exists():
    import os
    assert os.path.exists("requirements.txt")
    with open("requirements.txt", "r") as f:
        reqs = f.read()
    assert "groq" in reqs
    assert "streamlit" in reqs
