import os
import pytest
from unittest.mock import patch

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


class TestVertexStartupValidation:
    def test_non_vertex_model_skips_check(self):
        from agent.main import _check_vertex_ai_ready
        assert _check_vertex_ai_ready("anthropic/claude-opus-4-6") is None

    @patch.dict(os.environ, {}, clear=True)
    def test_missing_vertex_project(self):
        from agent.main import _check_vertex_ai_ready
        os.environ.pop("VERTEX_PROJECT", None)
        os.environ.pop("VERTEX_LOCATION", None)
        result = _check_vertex_ai_ready("vertex_ai/claude-opus-4-6")
        assert result is not None
        assert "VERTEX_PROJECT" in result

    @patch.dict(os.environ, {"VERTEX_PROJECT": "my-project"}, clear=True)
    def test_missing_vertex_location(self):
        from agent.main import _check_vertex_ai_ready
        os.environ.pop("VERTEX_LOCATION", None)
        result = _check_vertex_ai_ready("vertex_ai/claude-opus-4-6")
        assert result is not None
        assert "VERTEX_LOCATION" in result

    @patch.dict(os.environ, {"VERTEX_PROJECT": "my-project", "VERTEX_LOCATION": "us-east5"})
    def test_all_env_vars_set(self):
        from agent.main import _check_vertex_ai_ready
        result = _check_vertex_ai_ready("vertex_ai/claude-opus-4-6")
        if result is not None:
            assert "google-cloud-aiplatform" in result
