import os
import pytest

from agent.main import _is_valid_model_id


class TestVertexModelValidation:
    def test_vertex_ai_valid_model(self):
        assert _is_valid_model_id("vertex_ai/claude-opus-4-6") is True

    def test_vertex_ai_valid_sonnet(self):
        assert _is_valid_model_id("vertex_ai/claude-sonnet-4-5-20250929") is True

    def test_vertex_ai_valid_haiku(self):
        assert _is_valid_model_id("vertex_ai/claude-haiku-3-5-20241022") is True

    def test_vertex_ai_empty_model_name(self):
        assert _is_valid_model_id("vertex_ai/") is False

    def test_vertex_ai_no_slash(self):
        assert _is_valid_model_id("vertex_ai") is False

    def test_existing_anthropic_still_valid(self):
        assert _is_valid_model_id("anthropic/claude-opus-4-6") is True

    def test_existing_huggingface_still_valid(self):
        assert _is_valid_model_id("huggingface/fireworks-ai/MiniMaxAI/MiniMax-M2.5") is True

    def test_existing_openai_still_valid(self):
        assert _is_valid_model_id("openai/gpt-4") is True
