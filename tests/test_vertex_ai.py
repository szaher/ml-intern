import os
import pytest
from unittest.mock import patch

from agent.core.model_switcher import is_valid_model_id as _is_valid_model_id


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

    @patch.dict(os.environ, {"ANTHROPIC_VERTEX_PROJECT_ID": "my-project", "CLOUD_ML_REGION": "us-east5"}, clear=True)
    def test_alternative_env_vars_accepted(self):
        from agent.main import _check_vertex_ai_ready
        result = _check_vertex_ai_ready("vertex_ai/claude-opus-4-6")
        if result is not None:
            assert "google-cloud-aiplatform" in result
        assert os.environ.get("VERTEX_PROJECT") == "my-project"
        assert os.environ.get("VERTEX_LOCATION") == "us-east5"

    @patch.dict(os.environ, {"VERTEX_PROJECT": "canonical", "ANTHROPIC_VERTEX_PROJECT_ID": "alt"}, clear=True)
    def test_canonical_env_vars_take_precedence(self):
        from agent.main import _check_vertex_ai_ready, _resolve_vertex_env
        _resolve_vertex_env()
        assert os.environ.get("VERTEX_PROJECT") == "canonical"


class TestVertexTokenMap:
    def test_vertex_opus_context_window(self):
        from agent.core.session import _get_max_tokens_safe
        assert _get_max_tokens_safe("vertex_ai/claude-opus-4-6") >= 200_000

    def test_vertex_sonnet_context_window(self):
        from agent.core.session import _get_max_tokens_safe
        assert _get_max_tokens_safe("vertex_ai/claude-sonnet-4-5-20250929") >= 200_000

    def test_vertex_haiku_context_window(self):
        from agent.core.session import _get_max_tokens_safe
        assert _get_max_tokens_safe("vertex_ai/claude-haiku-3-5-20241022") >= 200_000

    def test_anthropic_opus_unchanged(self):
        from agent.core.session import _get_max_tokens_safe
        assert _get_max_tokens_safe("anthropic/claude-opus-4-6") >= 200_000


class TestVertexResearchFallback:
    def test_vertex_model_uses_same_model_for_research(self):
        from agent.tools.research_tool import _get_research_model
        result = _get_research_model("vertex_ai/claude-opus-4-6")
        assert result == "vertex_ai/claude-opus-4-6"

    def test_vertex_sonnet_stays_vertex_sonnet(self):
        from agent.tools.research_tool import _get_research_model
        result = _get_research_model("vertex_ai/claude-sonnet-4-6")
        assert result == "vertex_ai/claude-sonnet-4-6"

    def test_anthropic_fallback_unchanged(self):
        from agent.tools.research_tool import _get_research_model
        result = _get_research_model("anthropic/claude-opus-4-6")
        assert result == "anthropic/claude-sonnet-4-6"

    def test_huggingface_fallback_unchanged(self):
        from agent.tools.research_tool import _get_research_model
        model = "huggingface/fireworks-ai/MiniMaxAI/MiniMax-M2.5"
        result = _get_research_model(model)
        assert result == model
