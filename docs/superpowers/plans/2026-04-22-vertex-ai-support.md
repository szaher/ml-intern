# Vertex AI Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Allow users to run Claude models through Google Cloud Vertex AI using the `vertex_ai/` model prefix.

**Architecture:** Lean on LiteLLM's native `vertex_ai/` provider. Changes are limited to this project's validation layer, suggested models, token map, startup checks, optional dependency, and research sub-agent fallback.

**Tech Stack:** Python, LiteLLM, google-cloud-aiplatform (optional dep), pytest

---

## File Structure

| File | Action | Responsibility |
|------|--------|----------------|
| `pyproject.toml` | Modify | Add `vertex` optional dependency group |
| `agent/main.py` | Modify | Model validation, suggested models, startup check, help text |
| `agent/core/session.py` | Modify | Token map entries for `vertex_ai/` models |
| `agent/tools/research_tool.py` | Modify | Sub-agent fallback for `vertex_ai/` models |
| `tests/test_vertex_ai.py` | Create | Tests for all Vertex AI changes |

---

### Task 1: Add optional Vertex AI dependency

**Files:**
- Modify: `pyproject.toml:30-48`

- [ ] **Step 1: Add vertex optional dependency group**

In `pyproject.toml`, add the `vertex` group after the existing `eval` group, and include it in the `all` group:

```toml
# Vertex AI provider support
vertex = [
    "google-cloud-aiplatform>=1.38.0",
]
```

Update the `all` group to include vertex:

```toml
all = [
    "hf-agent[eval,dev,vertex]",
]
```

- [ ] **Step 2: Verify pyproject.toml parses correctly**

Run: `cd /Users/szaher/go/src/github.com/szaher/designs/hf-train/ml-intern && python -c "import tomllib; tomllib.load(open('pyproject.toml', 'rb')); print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add pyproject.toml
git commit -m "feat: add google-cloud-aiplatform as optional vertex dependency"
```

---

### Task 2: Write tests for model validation

**Files:**
- Create: `tests/test_vertex_ai.py`

- [ ] **Step 1: Write tests for `_is_valid_model_id` with vertex_ai prefix**

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/szaher/go/src/github.com/szaher/designs/hf-train/ml-intern && python -m pytest tests/test_vertex_ai.py::TestVertexModelValidation -v`
Expected: FAIL — `test_vertex_ai_valid_model`, `test_vertex_ai_valid_sonnet`, `test_vertex_ai_valid_haiku` fail because `_is_valid_model_id` doesn't accept `vertex_ai/` yet. The existing-provider tests should pass.

- [ ] **Step 3: Commit test file**

```bash
git add tests/test_vertex_ai.py
git commit -m "test: add failing tests for vertex_ai model validation"
```

---

### Task 3: Update model validation to accept vertex_ai/ prefix

**Files:**
- Modify: `agent/main.py:60-79`

- [ ] **Step 1: Update `_is_valid_model_id` to accept vertex_ai/**

Change line 76 from:

```python
    if model_id.startswith(("anthropic/", "openai/")):
```

to:

```python
    if model_id.startswith(("anthropic/", "openai/", "vertex_ai/")):
```

- [ ] **Step 2: Update the docstring**

Change the docstring (lines 61-68) to:

```python
    """Loose format check — lets users pick any inference-provider model.

    Accepts:
      • huggingface/<provider>/<org>/<model>  (HF router)
      • anthropic/<model>
      • openai/<model>
      • vertex_ai/<model>  (Claude via Google Cloud Vertex AI)
    Actual availability is verified by the provider when the first call
    is made; we don't want to maintain a hardcoded allowlist.
    """
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `cd /Users/szaher/go/src/github.com/szaher/designs/hf-train/ml-intern && python -m pytest tests/test_vertex_ai.py::TestVertexModelValidation -v`
Expected: All 8 tests PASS

- [ ] **Step 4: Commit**

```bash
git add agent/main.py
git commit -m "feat: accept vertex_ai/ prefix in model validation"
```

---

### Task 4: Add Vertex AI to suggested models and help text

**Files:**
- Modify: `agent/main.py:52-57` (SUGGESTED_MODELS)
- Modify: `agent/main.py:698-714` (/model command help text)

- [ ] **Step 1: Add Vertex AI entry to SUGGESTED_MODELS**

Change the `SUGGESTED_MODELS` list (lines 52-57) to:

```python
SUGGESTED_MODELS = [
    {"id": "anthropic/claude-opus-4-6", "label": "Claude Opus 4.6"},
    {"id": "vertex_ai/claude-opus-4-6", "label": "Claude Opus 4.6 (Vertex AI)"},
    {"id": "huggingface/fireworks-ai/MiniMaxAI/MiniMax-M2.5", "label": "MiniMax M2.5"},
    {"id": "huggingface/novita/moonshotai/kimi-k2.5", "label": "Kimi K2.5"},
    {"id": "huggingface/novita/zai-org/glm-5", "label": "GLM 5"},
]
```

- [ ] **Step 2: Update /model error message to include vertex_ai/**

Change the error message block (lines 709-714) from:

```python
            print(
                "Expected one of:\n"
                "  • huggingface/<provider>/<org>/<model>\n"
                "  • anthropic/<model>\n"
                "  • openai/<model>"
            )
```

to:

```python
            print(
                "Expected one of:\n"
                "  • huggingface/<provider>/<org>/<model>\n"
                "  • anthropic/<model>\n"
                "  • openai/<model>\n"
                "  • vertex_ai/<model>"
            )
```

- [ ] **Step 3: Verify by visual inspection**

Run: `cd /Users/szaher/go/src/github.com/szaher/designs/hf-train/ml-intern && python -c "from agent.main import SUGGESTED_MODELS; [print(m) for m in SUGGESTED_MODELS]"`
Expected: 5 models printed, including `vertex_ai/claude-opus-4-6`

- [ ] **Step 4: Commit**

```bash
git add agent/main.py
git commit -m "feat: add Vertex AI Claude to suggested models and help text"
```

---

### Task 5: Add Vertex AI entries to token map

**Files:**
- Modify: `agent/core/session.py:20-33`

- [ ] **Step 1: Write test for token map lookup**

Add to `tests/test_vertex_ai.py`:

```python
from agent.core.session import _get_max_tokens_safe


class TestVertexTokenMap:
    def test_vertex_opus_context_window(self):
        assert _get_max_tokens_safe("vertex_ai/claude-opus-4-6") == 200_000

    def test_vertex_sonnet_context_window(self):
        assert _get_max_tokens_safe("vertex_ai/claude-sonnet-4-5-20250929") == 200_000

    def test_vertex_haiku_context_window(self):
        assert _get_max_tokens_safe("vertex_ai/claude-haiku-3-5-20241022") == 200_000

    def test_anthropic_opus_unchanged(self):
        assert _get_max_tokens_safe("anthropic/claude-opus-4-6") == 200_000
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/szaher/go/src/github.com/szaher/designs/hf-train/ml-intern && python -m pytest tests/test_vertex_ai.py::TestVertexTokenMap -v`
Expected: FAIL — vertex entries not in the map yet (will fall through to litellm fallback, which may or may not return 200k)

- [ ] **Step 3: Add Vertex AI entries to `_MAX_TOKENS_MAP`**

Add after the Anthropic entries block (after line 28) in `agent/core/session.py`:

```python
    # Vertex AI (Claude via Google Cloud) — same context windows as direct Anthropic
    "vertex_ai/claude-opus-4-6": 200_000,
    "vertex_ai/claude-sonnet-4-5-20250929": 200_000,
    "vertex_ai/claude-haiku-3-5-20241022": 200_000,
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/szaher/go/src/github.com/szaher/designs/hf-train/ml-intern && python -m pytest tests/test_vertex_ai.py::TestVertexTokenMap -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add agent/core/session.py tests/test_vertex_ai.py
git commit -m "feat: add vertex_ai models to context window token map"
```

---

### Task 6: Add startup validation for Vertex AI

**Files:**
- Modify: `agent/main.py` (add `_check_vertex_ai_ready` function, call it from `main()`, `headless_main()`, and `/model` handler)

- [ ] **Step 1: Write tests for the validation function**

Add to `tests/test_vertex_ai.py`:

```python
from unittest.mock import patch


class TestVertexStartupValidation:
    def test_non_vertex_model_skips_check(self):
        from agent.main import _check_vertex_ai_ready
        # Should return None (no error) for non-vertex models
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
        # Result depends on whether google-cloud-aiplatform is installed.
        # If not installed, returns an error about the missing package.
        # If installed, returns None (all good).
        if result is not None:
            assert "google-cloud-aiplatform" in result
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/szaher/go/src/github.com/szaher/designs/hf-train/ml-intern && python -m pytest tests/test_vertex_ai.py::TestVertexStartupValidation -v`
Expected: FAIL — `_check_vertex_ai_ready` doesn't exist yet

- [ ] **Step 3: Implement `_check_vertex_ai_ready` in `agent/main.py`**

Add the function after `_is_valid_model_id` (after line 79):

```python
def _check_vertex_ai_ready(model_name: str) -> str | None:
    """Check Vertex AI prerequisites. Returns an error message or None if ready."""
    if not model_name.startswith("vertex_ai/"):
        return None

    missing = []
    if not os.environ.get("VERTEX_PROJECT"):
        missing.append("VERTEX_PROJECT")
    if not os.environ.get("VERTEX_LOCATION"):
        missing.append("VERTEX_LOCATION")
    if missing:
        return (
            f"Vertex AI model selected ({model_name}) but required environment "
            f"variables are not set: {', '.join(missing)}\n"
            f"Set them in your .env file or shell:\n"
            f"  export VERTEX_PROJECT=my-gcp-project\n"
            f"  export VERTEX_LOCATION=us-east5"
        )

    try:
        import google.cloud.aiplatform  # noqa: F401
    except ImportError:
        return (
            f"Vertex AI model selected ({model_name}) but google-cloud-aiplatform "
            f"is not installed.\n"
            f"Install it with: uv pip install -e \".[vertex]\" or pip install -e \".[vertex]\""
        )

    return None
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/szaher/go/src/github.com/szaher/designs/hf-train/ml-intern && python -m pytest tests/test_vertex_ai.py::TestVertexStartupValidation -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Wire `_check_vertex_ai_ready` into `main()`**

In `main()`, add the check after config is loaded (after line 778 `config = load_config(config_path)`):

```python
    vertex_err = _check_vertex_ai_ready(config.model_name)
    if vertex_err:
        print(f"ERROR: {vertex_err}", file=sys.stderr)
        sys.exit(1)
```

- [ ] **Step 6: Wire `_check_vertex_ai_ready` into `headless_main()`**

In `headless_main()`, add the check after model override is applied (after line 927 `config.model_name = model`), before the print statements at line 932. Add it just before `print(f"Model: {config.model_name}", file=sys.stderr)`:

```python
    vertex_err = _check_vertex_ai_ready(config.model_name)
    if vertex_err:
        print(f"ERROR: {vertex_err}", file=sys.stderr)
        sys.exit(1)
```

- [ ] **Step 7: Wire `_check_vertex_ai_ready` into `/model` command handler**

In the `/model` command handler, add the check after validation passes but before switching the model. After line 715 (`return None` for invalid model), add:

```python
        vertex_err = _check_vertex_ai_ready(arg)
        if vertex_err:
            print(f"ERROR: {vertex_err}")
            return None
```

- [ ] **Step 8: Commit**

```bash
git add agent/main.py tests/test_vertex_ai.py
git commit -m "feat: add startup validation for Vertex AI prerequisites"
```

---

### Task 7: Update research sub-agent fallback

**Files:**
- Modify: `agent/tools/research_tool.py:242-247`

- [ ] **Step 1: Write test for research model fallback**

Add to `tests/test_vertex_ai.py`:

```python
from agent.tools.research_tool import _get_research_model


class TestVertexResearchFallback:
    def test_vertex_model_falls_back_to_vertex_sonnet(self):
        result = _get_research_model("vertex_ai/claude-opus-4-6")
        assert result == "vertex_ai/claude-sonnet-4-5-20250929"

    def test_vertex_sonnet_stays_vertex_sonnet(self):
        result = _get_research_model("vertex_ai/claude-sonnet-4-5-20250929")
        assert result == "vertex_ai/claude-sonnet-4-5-20250929"

    def test_anthropic_fallback_unchanged(self):
        result = _get_research_model("anthropic/claude-opus-4-6")
        assert result == "anthropic/claude-sonnet-4-6"

    def test_huggingface_fallback_unchanged(self):
        model = "huggingface/fireworks-ai/MiniMaxAI/MiniMax-M2.5"
        result = _get_research_model(model)
        assert result == model
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/szaher/go/src/github.com/szaher/designs/hf-train/ml-intern && python -m pytest tests/test_vertex_ai.py::TestVertexResearchFallback -v`
Expected: FAIL — `test_vertex_model_falls_back_to_vertex_sonnet` and `test_vertex_sonnet_stays_vertex_sonnet` fail

- [ ] **Step 3: Update `_get_research_model` in `agent/tools/research_tool.py`**

Change lines 242-247 from:

```python
def _get_research_model(main_model: str) -> str:
    """Pick a cheaper model for research based on the main model."""
    if "anthropic/" in main_model:
        return "anthropic/claude-sonnet-4-6"
    # For non-Anthropic models (HF router etc.), use the same model
    return main_model
```

to:

```python
def _get_research_model(main_model: str) -> str:
    """Pick a cheaper model for research based on the main model."""
    if main_model.startswith("vertex_ai/"):
        return "vertex_ai/claude-sonnet-4-5-20250929"
    if "anthropic/" in main_model:
        return "anthropic/claude-sonnet-4-6"
    return main_model
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/szaher/go/src/github.com/szaher/designs/hf-train/ml-intern && python -m pytest tests/test_vertex_ai.py::TestVertexResearchFallback -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add agent/tools/research_tool.py tests/test_vertex_ai.py
git commit -m "feat: research sub-agent falls back to Vertex AI sonnet for vertex_ai models"
```

---

### Task 8: Run full test suite and final commit

- [ ] **Step 1: Run all Vertex AI tests**

Run: `cd /Users/szaher/go/src/github.com/szaher/designs/hf-train/ml-intern && python -m pytest tests/test_vertex_ai.py -v`
Expected: All tests PASS (20 tests across 4 test classes)

- [ ] **Step 2: Verify model validation end-to-end**

Run: `cd /Users/szaher/go/src/github.com/szaher/designs/hf-train/ml-intern && python -c "from agent.main import _is_valid_model_id, SUGGESTED_MODELS; assert _is_valid_model_id('vertex_ai/claude-opus-4-6'); assert any(m['id'].startswith('vertex_ai/') for m in SUGGESTED_MODELS); print('All checks passed')"`
Expected: `All checks passed`

- [ ] **Step 3: Verify token map end-to-end**

Run: `cd /Users/szaher/go/src/github.com/szaher/designs/hf-train/ml-intern && python -c "from agent.core.session import _get_max_tokens_safe; assert _get_max_tokens_safe('vertex_ai/claude-opus-4-6') == 200_000; print('Token map OK')"`
Expected: `Token map OK`

- [ ] **Step 4: Verify startup check catches missing env vars**

Run: `cd /Users/szaher/go/src/github.com/szaher/designs/hf-train/ml-intern && VERTEX_PROJECT= VERTEX_LOCATION= python -c "from agent.main import _check_vertex_ai_ready; err = _check_vertex_ai_ready('vertex_ai/claude-opus-4-6'); assert err and 'VERTEX_PROJECT' in err; print('Startup check works')"`
Expected: `Startup check works`
