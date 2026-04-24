# Vertex AI Support for Claude Models

## Goal

Allow users to run Claude models (Opus, Sonnet, Haiku) through Google Cloud Vertex AI as an alternative to the direct Anthropic API. Users who have GCP Vertex AI access can use their existing credentials and billing without needing an Anthropic API key.

## Approach

Lean on LiteLLM's native `vertex_ai/` provider support. The project already routes all LLM calls through LiteLLM's `acompletion()`. LiteLLM handles Vertex AI authentication, request formatting, and response parsing natively when given a `vertex_ai/` prefixed model ID. The work is limited to updating this project's validation, UI, token mapping, dependency management, and startup checks.

## Model ID Format

Users specify Vertex AI models with the `vertex_ai/` prefix:

```
vertex_ai/claude-opus-4-6
vertex_ai/claude-sonnet-4-5-20250929
vertex_ai/claude-haiku-3-5-20241022
```

This mirrors the existing `anthropic/claude-opus-4-6` convention and matches LiteLLM's native naming.

## Authentication

Vertex AI requires a GCP project ID and region. Credentials are resolved in this order:

1. **Application Default Credentials (ADC)** — user runs `gcloud auth application-default login`. No file path needed.
2. **Service account JSON** — user sets `GOOGLE_APPLICATION_CREDENTIALS` env var pointing to a service account key file.

Both are standard GCP auth mechanisms handled by the `google-cloud-aiplatform` SDK, which LiteLLM delegates to.

**Required environment variables:**

| Variable | Description | Example |
|----------|-------------|---------|
| `VERTEX_PROJECT` | GCP project ID | `my-gcp-project-123` |
| `VERTEX_LOCATION` | GCP region | `us-east5` |

These can be set in the `.env` file or the user's shell. LiteLLM reads them automatically.

## Changes

### 1. Model validation (`agent/main.py`)

Update `_is_valid_model_id()` to accept the `vertex_ai/` prefix with the same validation logic as `anthropic/` and `openai/` — prefix + non-empty model name.

Update the error message and `/model` help text to list `vertex_ai/<model>` as an accepted format.

### 2. Suggested models list (`agent/main.py`)

Add one entry to `SUGGESTED_MODELS`:

```python
{"id": "vertex_ai/claude-opus-4-6", "label": "Claude Opus 4.6 (Vertex AI)"}
```

### 3. Token map (`agent/core/session.py`)

Add Vertex AI entries to `_MAX_TOKENS_MAP`. Context windows are identical to the direct Anthropic API:

```python
"vertex_ai/claude-opus-4-6": 200_000,
"vertex_ai/claude-sonnet-4-5-20250929": 200_000,
"vertex_ai/claude-haiku-3-5-20241022": 200_000,
```

### 4. Startup validation (`agent/main.py`)

When the selected model starts with `vertex_ai/`, check at startup:

1. `VERTEX_PROJECT` env var is set — error with clear message if missing.
2. `VERTEX_LOCATION` env var is set — error with clear message if missing.
3. `google-cloud-aiplatform` is importable — error with install instructions (`uv pip install -e ".[vertex]"` or `pip install -e ".[vertex]"`) if missing.

This runs after config is loaded, before the agent loop starts — in both `main()` (interactive) and `headless_main()` (single-prompt) code paths. Fail fast with a helpful message rather than letting users hit a cryptic LiteLLM error on first LLM call. The check should also run when `/model` switches to a `vertex_ai/` model mid-session.

### 5. Optional dependency (`pyproject.toml`)

Add a `vertex` optional dependency group:

```toml
[project.optional-dependencies]
vertex = [
    "google-cloud-aiplatform>=1.38.0",
]
```

Users install with `uv pip install -e ".[vertex]"` or `pip install -e ".[vertex]"`.

### 6. Research sub-agent fallback (`agent/tools/research_tool.py`)

Update `_get_research_model()` to handle `vertex_ai/` models. When the main model starts with `vertex_ai/`, the research sub-agent falls back to `vertex_ai/claude-sonnet-4-5-20250929` — staying on the same provider and credentials rather than requiring a separate Anthropic API key.

### 7. No changes required

- **`agent/core/agent_loop.py`**: `_resolve_hf_router_params()` already passes non-`huggingface/` models through unchanged. `vertex_ai/` models flow through to LiteLLM natively.
- **`agent/tools/research_tool.py` routing**: `_resolve_llm_params()` has the same pass-through behavior.
- **`agent/config.py`**: No config schema changes. Model name is a free-form string.
- **`backend/routes/agent.py`**: Uses `_resolve_hf_router_params()` which passes `vertex_ai/` through. No changes needed.
- **`configs/main_agent_config.json`**: Default model stays `anthropic/claude-opus-4-6`. Users switch via `/model` or `--model`.

## Files Modified

| File | Change |
|------|--------|
| `agent/main.py` | Validation, suggested models, startup check, help text |
| `agent/core/session.py` | Token map entries |
| `agent/tools/research_tool.py` | Sub-agent fallback model |
| `pyproject.toml` | Optional `[vertex]` dependency |
