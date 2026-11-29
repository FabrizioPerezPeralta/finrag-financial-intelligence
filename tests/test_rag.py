import pytest
from rag_engine import FinRAGEngine, SYSTEM_PROMPT

def test_engine_initialization_without_key():
    with pytest.raises(ValueError, match="Se requiere una API Key válida"):
        FinRAGEngine(groq_api_key="")

def test_system_prompt_integrity():
    assert "FinRAG" in SYSTEM_PROMPT
    assert "{context}" in SYSTEM_PROMPT
    assert "{question}" in SYSTEM_PROMPT
