import pytest

def test_system_prompt_structure():
    from rag_engine import SYSTEM_PROMPT
    assert "{context}" in SYSTEM_PROMPT
    assert "{question}" in SYSTEM_PROMPT
    assert "FinRAG" in SYSTEM_PROMPT

def test_engine_initialization_requires_api_key():
    from rag_engine import FinRAGEngine
    with pytest.raises(ValueError, match="Se requiere una API Key válida"):
        FinRAGEngine(groq_api_key="")

def test_raw_text_validation():
    from rag_engine import FinRAGEngine
    # Simular intento con texto vacío
    engine = FinRAGEngine(groq_api_key="dummy_key_for_test")
    with pytest.raises(ValueError, match="demasiado corto"):
        engine.process_raw_text("hola")
