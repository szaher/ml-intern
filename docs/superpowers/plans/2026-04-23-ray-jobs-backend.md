# Ray Jobs Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `ray_jobs` tool that lets the agent create RayClusters and submit training jobs on OpenShift AI via CodeFlare SDK, as an alternative to the existing HuggingFace jobs backend.

**Architecture:** A dedicated `ray_jobs` tool mirrors the existing `hf_jobs` pattern — tool class with operation routing, tool spec for the LLM, handler for the tool router. Three new files split by responsibility: cluster lifecycle (CodeFlare SDK), hardware profiles (Kubernetes API), and job operations (Ray Jobs API). The tool is independent of `hf_jobs`; both coexist.

**Tech Stack:** CodeFlare SDK (cluster lifecycle), Ray Jobs API (job submission/logs), Kubernetes client (hardware profile discovery), Pydantic (config)

---

## File Structure

### New files

| File | Responsibility |
|------|----------------|
| `agent/tools/ray_profiles.py` | Hardware profile discovery via Kubernetes API |
| `agent/tools/ray_cluster.py` | Cluster lifecycle (up/down/status/list) via CodeFlare SDK |
| `agent/tools/ray_jobs_tool.py` | Tool class, job operations (run/ps/logs/cancel), tool spec, handler |
| `tests/test_ray_config.py` | Config model tests |
| `tests/test_ray_profiles.py` | Hardware profile tests |
| `tests/test_ray_cluster.py` | Cluster lifecycle tests |
| `tests/test_ray_jobs_tool.py` | Tool class, spec, handler, approval, cleanup tests |

### Modified files

| File | Change |
|------|--------|
| `pyproject.toml` | Add `codeflare-sdk` optional `[ray]` dependency |
| `agent/config.py` | Add `RayConfig` model, optional `ray` field on `Config` |
| `configs/main_agent_config.json` | Add `ray` config block |
| `agent/core/session.py` | Add `_running_ray_job_ids` set |
| `agent/core/agent_loop.py` | Add `ray_jobs` approval logic, Ray job interrupt cleanup |
| `agent/core/tools.py` | Register `ray_jobs` tool spec and handler |
| `agent/prompts/system_prompt_v3.yaml` | Add Ray workflow instructions |

---

### Task 1: Config Layer — RayConfig Model and Dependencies

**Files:**
- Modify: `agent/config.py:21-30`
- Modify: `pyproject.toml:46-53`
- Modify: `configs/main_agent_config.json`
- Create: `tests/test_ray_config.py`

- [ ] **Step 1: Write failing test for RayConfig defaults**

```python
# tests/test_ray_config.py
from agent.config import RayConfig


class TestRayConfig:
    def test_default_values(self):
        cfg = RayConfig()
        assert cfg.namespace == "default"
        assert cfg.image is None
        assert cfg.default_num_workers == 1
        assert cfg.default_gpu_per_worker == 1

    def test_custom_values(self):
        cfg = RayConfig(
            namespace="ml-training",
            image="quay.io/my-org/ray-train:latest",
            default_num_workers=4,
            default_gpu_per_worker=2,
        )
        assert cfg.namespace == "ml-training"
        assert cfg.image == "quay.io/my-org/ray-train:latest"
        assert cfg.default_num_workers == 4
        assert cfg.default_gpu_per_worker == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/szaher/go/src/github.com/szaher/designs/hf-train/ml-intern && python -m pytest tests/test_ray_config.py -v`
Expected: FAIL with `ImportError: cannot import name 'RayConfig'`

- [ ] **Step 3: Add RayConfig model to config.py**

In `agent/config.py`, add `RayConfig` class before `Config`, and add `ray` field to `Config`:

```python
class RayConfig(BaseModel):
    namespace: str = "default"
    image: str | None = None
    default_num_workers: int = 1
    default_gpu_per_worker: int = 1


class Config(BaseModel):
    """Configuration manager"""

    model_name: str
    mcpServers: dict[str, MCPServerConfig] = {}
    save_sessions: bool = True
    session_dataset_repo: str = "akseljoonas/hf-agent-sessions"
    auto_save_interval: int = 3
    yolo_mode: bool = False
    max_iterations: int = 300

    # Permission control parameters
    confirm_cpu_jobs: bool = True
    auto_file_upload: bool = False

    # Ray cluster configuration (optional)
    ray: RayConfig | None = None
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_ray_config.py -v`
Expected: PASS

- [ ] **Step 5: Write test for Config with ray field**

Add to `tests/test_ray_config.py`:

```python
from agent.config import Config, RayConfig


class TestConfigWithRay:
    def test_config_ray_none_by_default(self):
        cfg = Config(model_name="anthropic/claude-opus-4-6")
        assert cfg.ray is None

    def test_config_with_ray(self):
        cfg = Config(
            model_name="anthropic/claude-opus-4-6",
            ray=RayConfig(namespace="ml-training"),
        )
        assert cfg.ray is not None
        assert cfg.ray.namespace == "ml-training"

    def test_config_with_ray_from_dict(self):
        cfg = Config.model_validate({
            "model_name": "anthropic/claude-opus-4-6",
            "ray": {
                "namespace": "ml-training",
                "image": "quay.io/custom:latest",
                "default_num_workers": 2,
                "default_gpu_per_worker": 1,
            },
        })
        assert cfg.ray.namespace == "ml-training"
        assert cfg.ray.image == "quay.io/custom:latest"
```

- [ ] **Step 6: Run test to verify it passes**

Run: `python -m pytest tests/test_ray_config.py -v`
Expected: PASS (no new code needed — Pydantic handles this)

- [ ] **Step 7: Add ray optional dependency to pyproject.toml**

In `pyproject.toml`, add `ray` group after `vertex` and update `all`:

```toml
# Ray/CodeFlare cluster support
ray = [
    "codeflare-sdk>=0.23.0",
]

# All dependencies (eval + dev + vertex + ray)
all = [
    "hf-agent[eval,dev,vertex,ray]",
]
```

- [ ] **Step 8: Add ray config block to main_agent_config.json**

Update `configs/main_agent_config.json` to add the `ray` key:

```json
{
  "model_name": "anthropic/claude-opus-4-6",
  "save_sessions": true,
  "session_dataset_repo": "akseljoonas/hf-agent-sessions",
  "yolo_mode": false,
  "confirm_cpu_jobs": true,
  "auto_file_upload": true,
  "ray": {
    "namespace": "default",
    "image": null,
    "default_num_workers": 1,
    "default_gpu_per_worker": 1
  },
  "mcpServers": {
    "hf-mcp-server": {
      "transport": "http",
      "url": "https://huggingface.co/mcp?login"
    }
  }
}
```

- [ ] **Step 9: Run all tests**

Run: `python -m pytest tests/test_ray_config.py -v`
Expected: All PASS

- [ ] **Step 10: Commit**

```bash
git add agent/config.py pyproject.toml configs/main_agent_config.json tests/test_ray_config.py
git commit -m "feat: add RayConfig model and codeflare-sdk optional dependency"
```

---

### Task 2: Hardware Profile Discovery

**Files:**
- Create: `agent/tools/ray_profiles.py`
- Create: `tests/test_ray_profiles.py`

- [ ] **Step 1: Write failing test for list_hardware_profiles**

```python
# tests/test_ray_profiles.py
from unittest.mock import patch, MagicMock

from agent.tools.ray_profiles import list_hardware_profiles, format_profiles_table


class TestListHardwareProfiles:
    def test_returns_error_when_kubernetes_not_installed(self):
        with patch.dict("sys.modules", {"kubernetes": None, "kubernetes.client": None, "kubernetes.config": None}):
            # Force reimport
            import importlib
            import agent.tools.ray_profiles as mod
            importlib.reload(mod)
            result = mod.list_hardware_profiles()
            assert len(result) == 1
            assert "error" in result[0]
            assert "kubernetes" in result[0]["error"].lower()

    @patch("agent.tools.ray_profiles._get_k8s_custom_api")
    def test_returns_profiles_from_cluster(self, mock_api):
        mock_api.return_value.list_namespaced_custom_object.return_value = {
            "items": [
                {
                    "metadata": {"name": "nvidia-gpu-a100"},
                    "spec": {
                        "displayName": "NVIDIA A100 80GB",
                        "description": "A100 GPU for large model training",
                        "nodeResources": [
                            {
                                "name": "nvidia.com/gpu",
                                "requests": 1,
                                "limits": 1,
                            }
                        ],
                    },
                },
            ]
        }
        result = list_hardware_profiles(namespace="redhat-ods-applications")
        assert len(result) == 1
        assert result[0]["name"] == "nvidia-gpu-a100"
        assert result[0]["display_name"] == "NVIDIA A100 80GB"

    @patch("agent.tools.ray_profiles._get_k8s_custom_api")
    def test_returns_empty_list_when_no_profiles(self, mock_api):
        mock_api.return_value.list_namespaced_custom_object.return_value = {"items": []}
        result = list_hardware_profiles()
        assert result == []

    @patch("agent.tools.ray_profiles._get_k8s_custom_api")
    def test_handles_api_error_gracefully(self, mock_api):
        mock_api.return_value.list_namespaced_custom_object.side_effect = Exception("connection refused")
        result = list_hardware_profiles()
        assert len(result) == 1
        assert "error" in result[0]


class TestFormatProfilesTable:
    def test_formats_profiles_as_markdown(self):
        profiles = [
            {
                "name": "nvidia-gpu-a100",
                "display_name": "NVIDIA A100 80GB",
                "description": "Large training GPU",
                "node_resources": [
                    {"name": "nvidia.com/gpu", "requests": 1, "limits": 1},
                    {"name": "memory", "requests": "128Gi", "limits": "128Gi"},
                ],
            },
        ]
        table = format_profiles_table(profiles)
        assert "nvidia-gpu-a100" in table
        assert "NVIDIA A100 80GB" in table

    def test_formats_empty_list(self):
        table = format_profiles_table([])
        assert "no hardware profiles" in table.lower()

    def test_formats_error_result(self):
        profiles = [{"error": "Cannot connect"}]
        table = format_profiles_table(profiles)
        assert "Cannot connect" in table
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ray_profiles.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent.tools.ray_profiles'`

- [ ] **Step 3: Implement ray_profiles.py**

```python
# agent/tools/ray_profiles.py
"""OpenShift AI hardware profile discovery via Kubernetes API."""

import logging
from typing import Any

logger = logging.getLogger(__name__)

# OpenShift AI stores hardware profiles as CRs in the dashboard namespace
_HW_PROFILE_GROUP = "dashboard.opendatahub.io"
_HW_PROFILE_VERSION = "v1"
_HW_PROFILE_PLURAL = "hardwareprofiles"
_DEFAULT_NAMESPACE = "redhat-ods-applications"


def _get_k8s_custom_api():
    """Load kubeconfig and return a CustomObjectsApi client."""
    from kubernetes import client, config as k8s_config

    try:
        k8s_config.load_kube_config()
    except Exception:
        k8s_config.load_incluster_config()
    return client.CustomObjectsApi()


def list_hardware_profiles(
    namespace: str = _DEFAULT_NAMESPACE,
) -> list[dict[str, Any]]:
    """List available hardware profiles from OpenShift AI."""
    try:
        from kubernetes import client, config as k8s_config  # noqa: F401
    except ImportError:
        return [
            {
                "error": (
                    "kubernetes package not installed. "
                    "Install with: pip install kubernetes"
                )
            }
        ]

    try:
        api = _get_k8s_custom_api()
        response = api.list_namespaced_custom_object(
            group=_HW_PROFILE_GROUP,
            version=_HW_PROFILE_VERSION,
            namespace=namespace,
            plural=_HW_PROFILE_PLURAL,
        )
    except Exception as e:
        logger.warning("Failed to list hardware profiles: %s", e)
        return [{"error": f"Failed to list hardware profiles: {e}"}]

    profiles = []
    for item in response.get("items", []):
        spec = item.get("spec", {})
        profiles.append(
            {
                "name": item["metadata"]["name"],
                "display_name": spec.get(
                    "displayName", item["metadata"]["name"]
                ),
                "description": spec.get("description", ""),
                "node_resources": spec.get("nodeResources", []),
            }
        )
    return profiles


def format_profiles_table(profiles: list[dict[str, Any]]) -> str:
    """Format hardware profiles as a markdown table."""
    if not profiles:
        return "No hardware profiles found in the cluster."

    if len(profiles) == 1 and "error" in profiles[0]:
        return f"Error: {profiles[0]['error']}"

    lines = ["| Name | Display Name | Description | Resources |"]
    lines.append("|------|-------------|-------------|-----------|")
    for p in profiles:
        resources = ", ".join(
            f"{r['name']}: {r.get('limits', r.get('requests', '?'))}"
            for r in p.get("node_resources", [])
        )
        lines.append(
            f"| {p['name']} | {p['display_name']} | {p['description']} | {resources} |"
        )
    return "\n".join(lines)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_ray_profiles.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add agent/tools/ray_profiles.py tests/test_ray_profiles.py
git commit -m "feat: add OpenShift AI hardware profile discovery"
```

---

### Task 3: Cluster Lifecycle via CodeFlare SDK

**Files:**
- Create: `agent/tools/ray_cluster.py`
- Create: `tests/test_ray_cluster.py`

- [ ] **Step 1: Write failing tests for cluster operations**

```python
# tests/test_ray_cluster.py
from unittest.mock import patch, MagicMock, AsyncMock
import pytest

from agent.tools.ray_cluster import (
    cluster_up,
    cluster_down,
    cluster_status,
    cluster_list,
)


class TestClusterUp:
    @patch("agent.tools.ray_cluster._get_codeflare_cluster")
    def test_returns_error_when_codeflare_not_installed(self, mock_get):
        mock_get.side_effect = ImportError("No module named 'codeflare_sdk'")
        result = cluster_up(
            name="test-cluster",
            namespace="default",
            num_workers=1,
            hardware_profile="nvidia-gpu-a100",
        )
        assert "error" in result
        assert "codeflare" in result["error"].lower()

    @patch("agent.tools.ray_cluster._get_codeflare_cluster")
    def test_creates_cluster_successfully(self, mock_get):
        mock_cluster = MagicMock()
        mock_cluster.status.return_value = MagicMock(name="Ready")
        mock_cluster.cluster_dashboard_uri.return_value = "http://ray-dashboard:8265"
        mock_get.return_value = mock_cluster

        result = cluster_up(
            name="train-cluster",
            namespace="ml-training",
            num_workers=2,
            hardware_profile="nvidia-gpu-a100",
        )
        assert result["name"] == "train-cluster"
        assert "dashboard_url" in result
        mock_cluster.up.assert_called_once()
        mock_cluster.wait_ready.assert_called_once()


class TestClusterDown:
    @patch("agent.tools.ray_cluster._get_existing_cluster")
    def test_tears_down_cluster(self, mock_get):
        mock_cluster = MagicMock()
        mock_get.return_value = mock_cluster

        result = cluster_down(name="train-cluster", namespace="default")
        assert result["status"] == "torn_down"
        mock_cluster.down.assert_called_once()

    @patch("agent.tools.ray_cluster._get_existing_cluster")
    def test_returns_error_for_missing_cluster(self, mock_get):
        mock_get.side_effect = ValueError("Cluster 'nope' not found")
        result = cluster_down(name="nope", namespace="default")
        assert "error" in result


class TestClusterStatus:
    @patch("agent.tools.ray_cluster._get_existing_cluster")
    def test_returns_cluster_state(self, mock_get):
        mock_cluster = MagicMock()
        mock_cluster.status.return_value = MagicMock(name="Ready")
        mock_cluster.cluster_dashboard_uri.return_value = "http://ray:8265"
        mock_get.return_value = mock_cluster

        result = cluster_status(name="train-cluster", namespace="default")
        assert result["name"] == "train-cluster"
        assert "status" in result
        assert "dashboard_url" in result


class TestClusterList:
    @patch("agent.tools.ray_cluster._list_all_clusters")
    def test_returns_formatted_list(self, mock_list):
        mock_list.return_value = [
            MagicMock(
                name="cluster-a",
                status=MagicMock(name="Ready"),
                num_workers=2,
            ),
        ]
        result = cluster_list(namespace="default")
        assert isinstance(result, list)

    @patch("agent.tools.ray_cluster._list_all_clusters")
    def test_returns_empty_list(self, mock_list):
        mock_list.return_value = []
        result = cluster_list(namespace="default")
        assert result == []

    def test_returns_error_when_codeflare_not_installed(self):
        with patch("agent.tools.ray_cluster._list_all_clusters") as mock_list:
            mock_list.side_effect = ImportError("No module named 'codeflare_sdk'")
            result = cluster_list(namespace="default")
            assert isinstance(result, list)
            assert len(result) == 1
            assert "error" in result[0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ray_cluster.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent.tools.ray_cluster'`

- [ ] **Step 3: Implement ray_cluster.py**

```python
# agent/tools/ray_cluster.py
"""RayCluster lifecycle management via CodeFlare SDK."""

import logging
from typing import Any

logger = logging.getLogger(__name__)

_WAIT_READY_TIMEOUT = 300  # 5 minutes


def _get_codeflare_cluster(
    name: str,
    namespace: str,
    num_workers: int,
    hardware_profile: str,
    image: str | None = None,
    gpu_per_worker: int = 1,
):
    """Build and return a CodeFlare Cluster object (not yet started)."""
    from codeflare_sdk import Cluster, ClusterConfiguration

    config = ClusterConfiguration(
        name=name,
        namespace=namespace,
        num_workers=num_workers,
        head_gpus=0,
        num_gpus=gpu_per_worker,
        hardware_profile=hardware_profile,
        image=image or "",  # empty string = SDK default
    )
    return Cluster(config)


def _get_existing_cluster(name: str, namespace: str):
    """Retrieve an existing cluster by name."""
    from codeflare_sdk import Cluster

    return Cluster.get(name=name, namespace=namespace)


def _list_all_clusters(namespace: str):
    """List all clusters in a namespace."""
    from codeflare_sdk import list_all_clusters

    return list_all_clusters(namespace=namespace)


def cluster_up(
    name: str,
    namespace: str,
    num_workers: int,
    hardware_profile: str,
    image: str | None = None,
    gpu_per_worker: int = 1,
    timeout: int = _WAIT_READY_TIMEOUT,
) -> dict[str, Any]:
    """Create a RayCluster and wait for it to become ready."""
    try:
        cluster = _get_codeflare_cluster(
            name=name,
            namespace=namespace,
            num_workers=num_workers,
            hardware_profile=hardware_profile,
            image=image,
            gpu_per_worker=gpu_per_worker,
        )
    except ImportError:
        return {
            "error": (
                "codeflare-sdk is not installed. "
                "Install with: pip install 'hf-agent[ray]'"
            )
        }
    except Exception as e:
        return {"error": f"Failed to configure cluster: {e}"}

    try:
        cluster.up()
        cluster.wait_ready(timeout=timeout)
    except Exception as e:
        return {"error": f"Cluster creation failed: {e}"}

    try:
        dashboard_url = cluster.cluster_dashboard_uri()
    except Exception:
        dashboard_url = "unavailable"

    return {
        "name": name,
        "namespace": namespace,
        "num_workers": num_workers,
        "hardware_profile": hardware_profile,
        "status": "ready",
        "dashboard_url": dashboard_url,
    }


def cluster_down(name: str, namespace: str) -> dict[str, Any]:
    """Tear down an existing RayCluster."""
    try:
        cluster = _get_existing_cluster(name, namespace)
        cluster.down()
        return {"name": name, "status": "torn_down"}
    except ImportError:
        return {"error": "codeflare-sdk is not installed."}
    except Exception as e:
        return {"error": f"Failed to tear down cluster '{name}': {e}"}


def cluster_status(name: str, namespace: str) -> dict[str, Any]:
    """Check the state of a RayCluster."""
    try:
        cluster = _get_existing_cluster(name, namespace)
        status = cluster.status()
        try:
            dashboard_url = cluster.cluster_dashboard_uri()
        except Exception:
            dashboard_url = "unavailable"
        return {
            "name": name,
            "namespace": namespace,
            "status": str(status),
            "dashboard_url": dashboard_url,
        }
    except ImportError:
        return {"error": "codeflare-sdk is not installed."}
    except Exception as e:
        return {"error": f"Failed to get cluster status: {e}"}


def cluster_list(namespace: str) -> list[dict[str, Any]]:
    """List all RayClusters in a namespace."""
    try:
        clusters = _list_all_clusters(namespace)
    except ImportError:
        return [{"error": "codeflare-sdk is not installed."}]
    except Exception as e:
        return [{"error": f"Failed to list clusters: {e}"}]

    result = []
    for c in clusters:
        try:
            result.append({
                "name": c.name,
                "status": str(c.status()),
                "num_workers": getattr(c, "num_workers", "?"),
            })
        except Exception:
            result.append({"name": getattr(c, "name", "unknown"), "status": "error"})
    return result


def format_cluster_list(clusters: list[dict[str, Any]]) -> str:
    """Format cluster list as markdown table."""
    if not clusters:
        return "No RayClusters found in namespace."
    if len(clusters) == 1 and "error" in clusters[0]:
        return f"Error: {clusters[0]['error']}"

    lines = ["| Name | Status | Workers |"]
    lines.append("|------|--------|---------|")
    for c in clusters:
        lines.append(f"| {c.get('name', '?')} | {c.get('status', '?')} | {c.get('num_workers', '?')} |")
    return "\n".join(lines)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_ray_cluster.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add agent/tools/ray_cluster.py tests/test_ray_cluster.py
git commit -m "feat: add RayCluster lifecycle management via CodeFlare SDK"
```

---

### Task 4: Session State — Running Ray Job IDs

**Files:**
- Modify: `agent/core/session.py:115`
- Create: `tests/test_ray_session.py`

- [ ] **Step 1: Write failing test for _running_ray_job_ids**

```python
# tests/test_ray_session.py
import asyncio
from unittest.mock import MagicMock

from agent.core.session import Session
from agent.config import Config


class TestSessionRayJobIds:
    def test_session_has_running_ray_job_ids(self):
        queue = asyncio.Queue()
        config = Config(model_name="anthropic/claude-opus-4-6")
        router = MagicMock()
        router.get_tool_specs_for_llm.return_value = []
        session = Session(event_queue=queue, config=config, tool_router=router)
        assert hasattr(session, "_running_ray_job_ids")
        assert isinstance(session._running_ray_job_ids, set)
        assert len(session._running_ray_job_ids) == 0

    def test_ray_job_ids_independent_of_hf_job_ids(self):
        queue = asyncio.Queue()
        config = Config(model_name="anthropic/claude-opus-4-6")
        router = MagicMock()
        router.get_tool_specs_for_llm.return_value = []
        session = Session(event_queue=queue, config=config, tool_router=router)
        session._running_job_ids.add("hf-job-1")
        session._running_ray_job_ids.add("ray-job-1")
        assert "hf-job-1" in session._running_job_ids
        assert "ray-job-1" in session._running_ray_job_ids
        assert "ray-job-1" not in session._running_job_ids
        assert "hf-job-1" not in session._running_ray_job_ids
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ray_session.py -v`
Expected: FAIL with `AttributeError: 'Session' object has no attribute '_running_ray_job_ids'`

- [ ] **Step 3: Add _running_ray_job_ids to Session.__init__**

In `agent/core/session.py`, add after line 115 (`self._running_job_ids: set[str] = set()`):

```python
        self._running_ray_job_ids: set[str] = set()  # Ray job IDs currently executing
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_ray_session.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add agent/core/session.py tests/test_ray_session.py
git commit -m "feat: add _running_ray_job_ids set to Session"
```

---

### Task 5: Approval Logic and Interrupt Cleanup

**Files:**
- Modify: `agent/core/agent_loop.py:99-166` (approval) and `244-267` (cleanup)
- Create: `tests/test_ray_approval.py`

- [ ] **Step 1: Write failing tests for ray_jobs approval**

```python
# tests/test_ray_approval.py
from agent.core.agent_loop import _needs_approval
from agent.config import Config


class TestRayJobsApproval:
    def test_cluster_up_requires_approval(self):
        assert _needs_approval("ray_jobs", {"operation": "cluster up"}) is True

    def test_cluster_down_requires_approval(self):
        assert _needs_approval("ray_jobs", {"operation": "cluster down"}) is True

    def test_run_requires_approval(self):
        assert _needs_approval("ray_jobs", {"operation": "run"}) is True

    def test_cluster_status_no_approval(self):
        assert _needs_approval("ray_jobs", {"operation": "cluster status"}) is False

    def test_cluster_list_no_approval(self):
        assert _needs_approval("ray_jobs", {"operation": "cluster list"}) is False

    def test_ps_no_approval(self):
        assert _needs_approval("ray_jobs", {"operation": "ps"}) is False

    def test_logs_no_approval(self):
        assert _needs_approval("ray_jobs", {"operation": "logs"}) is False

    def test_cancel_no_approval(self):
        assert _needs_approval("ray_jobs", {"operation": "cancel"}) is False

    def test_profiles_no_approval(self):
        assert _needs_approval("ray_jobs", {"operation": "profiles"}) is False

    def test_yolo_mode_skips_ray_approval(self):
        config = Config(model_name="test", yolo_mode=True)
        assert _needs_approval("ray_jobs", {"operation": "cluster up"}, config) is False
        assert _needs_approval("ray_jobs", {"operation": "run"}, config) is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ray_approval.py -v`
Expected: FAIL — `_needs_approval` returns `False` for all ray_jobs operations (no ray_jobs case exists yet)

- [ ] **Step 3: Add ray_jobs approval logic to _needs_approval**

In `agent/core/agent_loop.py`, add after the `hf_jobs` block (after line 136) and before the `hf_private_repos` block:

```python
    if tool_name == "ray_jobs":
        operation = tool_args.get("operation", "")
        if operation in ("cluster up", "run", "cluster down"):
            return True
        return False
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_ray_approval.py -v`
Expected: PASS

- [ ] **Step 5: Write test for Ray job cleanup on cancel**

Add to `tests/test_ray_approval.py`:

```python
import asyncio
import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from agent.core.agent_loop import _cleanup_on_cancel
from agent.core.session import Session
from agent.config import Config


class TestRayCleanupOnCancel:
    @pytest.mark.asyncio
    async def test_cancels_running_ray_jobs(self):
        queue = asyncio.Queue()
        config = Config(model_name="anthropic/claude-opus-4-6")
        router = MagicMock()
        router.get_tool_specs_for_llm.return_value = []
        session = Session(event_queue=queue, config=config, tool_router=router)
        session._running_ray_job_ids.add("raysubmit_abc123")

        mock_client = MagicMock()
        with patch(
            "agent.core.agent_loop._cancel_ray_jobs", new_callable=AsyncMock
        ) as mock_cancel:
            await _cleanup_on_cancel(session)
            mock_cancel.assert_called_once()

    @pytest.mark.asyncio
    async def test_clears_ray_job_ids_after_cancel(self):
        queue = asyncio.Queue()
        config = Config(model_name="anthropic/claude-opus-4-6")
        router = MagicMock()
        router.get_tool_specs_for_llm.return_value = []
        session = Session(event_queue=queue, config=config, tool_router=router)
        session._running_ray_job_ids.add("raysubmit_abc123")

        with patch(
            "agent.core.agent_loop._cancel_ray_jobs", new_callable=AsyncMock
        ):
            await _cleanup_on_cancel(session)
            assert len(session._running_ray_job_ids) == 0
```

- [ ] **Step 6: Run test to verify it fails**

Run: `python -m pytest tests/test_ray_approval.py::TestRayCleanupOnCancel -v`
Expected: FAIL — `_cancel_ray_jobs` doesn't exist

- [ ] **Step 7: Add Ray job cleanup to agent_loop.py**

Add a `_cancel_ray_jobs` helper function before `_cleanup_on_cancel`, and update `_cleanup_on_cancel` to call it:

```python
async def _cancel_ray_jobs(session: Session) -> None:
    """Cancel running Ray jobs on interrupt."""
    ray_job_ids = list(session._running_ray_job_ids)
    if not ray_job_ids:
        return
    try:
        from ray.job_submission import JobSubmissionClient
    except ImportError:
        logger.warning("ray not installed — cannot cancel Ray jobs")
        session._running_ray_job_ids.clear()
        return

    for job_id in ray_job_ids:
        try:
            # Job ID format: "raysubmit_xxx@http://dashboard:8265"
            # We store the dashboard URL alongside the job ID
            parts = job_id.split("@", 1)
            raw_id = parts[0]
            dashboard = parts[1] if len(parts) > 1 else None
            if dashboard:
                client = JobSubmissionClient(dashboard)
                await asyncio.to_thread(client.stop_job, raw_id)
                logger.info("Cancelled Ray job %s on interrupt", raw_id)
        except Exception as e:
            logger.warning("Failed to cancel Ray job %s: %s", job_id, e)
    session._running_ray_job_ids.clear()
```

Then update `_cleanup_on_cancel` to add at the end (after the HF jobs block):

```python
    # Cancel running Ray jobs
    await _cancel_ray_jobs(session)
```

- [ ] **Step 8: Run test to verify it passes**

Run: `python -m pytest tests/test_ray_approval.py -v`
Expected: PASS

- [ ] **Step 9: Commit**

```bash
git add agent/core/agent_loop.py tests/test_ray_approval.py
git commit -m "feat: add ray_jobs approval logic and interrupt cleanup"
```

---

### Task 6: Ray Jobs Tool — Tool Class, Spec, and Handler

**Files:**
- Create: `agent/tools/ray_jobs_tool.py`
- Create: `tests/test_ray_jobs_tool.py`

This is the largest task. The tool class routes operations to cluster, job, and profile functions.

- [ ] **Step 1: Write failing tests for RayJobsTool operation routing**

```python
# tests/test_ray_jobs_tool.py
import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from agent.tools.ray_jobs_tool import (
    RayJobsTool,
    RAY_JOBS_TOOL_SPEC,
    ray_jobs_handler,
)
from agent.config import RayConfig


class TestRayJobsToolSpec:
    def test_spec_has_required_fields(self):
        assert RAY_JOBS_TOOL_SPEC["name"] == "ray_jobs"
        assert "description" in RAY_JOBS_TOOL_SPEC
        assert "parameters" in RAY_JOBS_TOOL_SPEC

    def test_spec_operations_enum(self):
        ops = RAY_JOBS_TOOL_SPEC["parameters"]["properties"]["operation"]["enum"]
        assert "cluster up" in ops
        assert "cluster down" in ops
        assert "cluster status" in ops
        assert "cluster list" in ops
        assert "run" in ops
        assert "ps" in ops
        assert "logs" in ops
        assert "cancel" in ops
        assert "profiles" in ops

    def test_spec_required_field_is_operation(self):
        assert RAY_JOBS_TOOL_SPEC["parameters"]["required"] == ["operation"]


class TestRayJobsToolRouting:
    @pytest.mark.asyncio
    async def test_routes_cluster_up(self):
        tool = RayJobsTool(ray_config=RayConfig())
        with patch("agent.tools.ray_jobs_tool.cluster_up") as mock:
            mock.return_value = {"name": "c1", "status": "ready", "dashboard_url": "http://x"}
            result = await tool.execute({
                "operation": "cluster up",
                "name": "c1",
                "num_workers": 2,
                "hardware_profile": "a100",
            })
            assert not result.get("isError")
            mock.assert_called_once()

    @pytest.mark.asyncio
    async def test_routes_cluster_down(self):
        tool = RayJobsTool(ray_config=RayConfig())
        with patch("agent.tools.ray_jobs_tool.cluster_down") as mock:
            mock.return_value = {"name": "c1", "status": "torn_down"}
            result = await tool.execute({
                "operation": "cluster down",
                "name": "c1",
            })
            assert not result.get("isError")

    @pytest.mark.asyncio
    async def test_routes_cluster_status(self):
        tool = RayJobsTool(ray_config=RayConfig())
        with patch("agent.tools.ray_jobs_tool.cluster_status") as mock:
            mock.return_value = {"name": "c1", "status": "ready", "dashboard_url": "http://x"}
            result = await tool.execute({
                "operation": "cluster status",
                "name": "c1",
            })
            assert not result.get("isError")

    @pytest.mark.asyncio
    async def test_routes_cluster_list(self):
        tool = RayJobsTool(ray_config=RayConfig())
        with patch("agent.tools.ray_jobs_tool.cluster_list") as mock:
            mock.return_value = []
            result = await tool.execute({"operation": "cluster list"})
            assert not result.get("isError")

    @pytest.mark.asyncio
    async def test_routes_profiles(self):
        tool = RayJobsTool(ray_config=RayConfig())
        with patch("agent.tools.ray_jobs_tool.list_hardware_profiles") as mock:
            mock.return_value = []
            result = await tool.execute({"operation": "profiles"})
            assert not result.get("isError")

    @pytest.mark.asyncio
    async def test_unknown_operation_returns_error(self):
        tool = RayJobsTool(ray_config=RayConfig())
        result = await tool.execute({"operation": "nope"})
        assert result.get("isError")

    @pytest.mark.asyncio
    async def test_missing_operation_returns_error(self):
        tool = RayJobsTool(ray_config=RayConfig())
        result = await tool.execute({})
        assert result.get("isError")


class TestRayJobsToolRun:
    @pytest.mark.asyncio
    async def test_run_submits_job(self):
        tool = RayJobsTool(ray_config=RayConfig())
        mock_client = MagicMock()
        mock_client.submit_job.return_value = "raysubmit_abc123"
        mock_client.get_job_status.return_value = MagicMock(name="SUCCEEDED", value="SUCCEEDED")

        with patch("agent.tools.ray_jobs_tool._get_job_client", return_value=mock_client):
            with patch("agent.tools.ray_jobs_tool._stream_job_logs", new_callable=AsyncMock, return_value=("SUCCEEDED", ["log1"])):
                result = await tool.execute({
                    "operation": "run",
                    "cluster_name": "c1",
                    "script": "print('hello')",
                })
                assert not result.get("isError")
                mock_client.submit_job.assert_called_once()

    @pytest.mark.asyncio
    async def test_run_requires_cluster_name(self):
        tool = RayJobsTool(ray_config=RayConfig())
        result = await tool.execute({
            "operation": "run",
            "script": "print('hello')",
        })
        assert result.get("isError")
        assert "cluster_name" in result["formatted"].lower()


class TestRayJobsHandler:
    @pytest.mark.asyncio
    async def test_handler_delegates_to_tool(self):
        mock_session = MagicMock()
        mock_session.config = MagicMock()
        mock_session.config.ray = RayConfig()
        mock_session.send_event = AsyncMock()
        mock_session._running_ray_job_ids = set()

        with patch("agent.tools.ray_jobs_tool.RayJobsTool") as MockTool:
            mock_tool_instance = AsyncMock()
            mock_tool_instance.execute.return_value = {
                "formatted": "OK", "isError": False
            }
            MockTool.return_value = mock_tool_instance

            result_str, success = await ray_jobs_handler(
                {"operation": "profiles"}, session=mock_session
            )
            assert success
            assert result_str == "OK"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ray_jobs_tool.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'agent.tools.ray_jobs_tool'`

- [ ] **Step 3: Implement ray_jobs_tool.py — tool spec**

```python
# agent/tools/ray_jobs_tool.py
"""Ray Jobs tool — cluster lifecycle + job submission on OpenShift AI."""

import asyncio
import json
import logging
from typing import Any, Awaitable, Callable, Optional

from agent.config import RayConfig
from agent.core.session import Event
from agent.tools.ray_cluster import (
    cluster_down,
    cluster_list,
    cluster_status,
    cluster_up,
    format_cluster_list,
)
from agent.tools.ray_profiles import format_profiles_table, list_hardware_profiles
from agent.tools.types import ToolResult

logger = logging.getLogger(__name__)

_ANSI_RE = __import__("re").compile(r"\x1b\[[0-9;]*[a-zA-Z]|\x1b\].*?\x07")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


RAY_JOBS_TOOL_SPEC = {
    "name": "ray_jobs",
    "description": (
        "Manage Ray clusters and training jobs on OpenShift AI infrastructure.\n\n"
        "Use this tool when the user asks for Ray, distributed training, or targeting "
        "their own infrastructure / OpenShift AI. Use hf_jobs for HuggingFace infrastructure.\n\n"
        "Workflow:\n"
        "1. Check hardware profiles: {'operation': 'profiles'}\n"
        "2. Check existing clusters: {'operation': 'cluster list'}\n"
        "3. Create cluster if needed: {'operation': 'cluster up', 'name': '...', "
        "'num_workers': 2, 'hardware_profile': '...'}\n"
        "4. Submit job: {'operation': 'run', 'cluster_name': '...', 'script': '...'}\n"
        "5. Monitor: {'operation': 'ps'}, {'operation': 'logs', 'job_id': '...'}\n"
        "6. Tear down when done: {'operation': 'cluster down', 'name': '...'}\n\n"
        "Only tear down clusters that you created — don't destroy pre-existing clusters."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": [
                    "cluster up",
                    "cluster down",
                    "cluster status",
                    "cluster list",
                    "run",
                    "ps",
                    "logs",
                    "cancel",
                    "profiles",
                ],
                "description": "Operation to execute.",
            },
            "name": {
                "type": "string",
                "description": "Cluster name. Required for: cluster up/down/status.",
            },
            "num_workers": {
                "type": "integer",
                "description": "Number of Ray workers. Used with: cluster up.",
            },
            "hardware_profile": {
                "type": "string",
                "description": (
                    "OpenShift AI hardware profile name (from 'profiles' operation). "
                    "Used with: cluster up."
                ),
            },
            "image": {
                "type": "string",
                "description": (
                    "Custom container image for the Ray cluster. "
                    "Optional — CodeFlare SDK default is used if omitted."
                ),
            },
            "cluster_name": {
                "type": "string",
                "description": "Target cluster for job submission. Required for: run. Optional for: ps.",
            },
            "script": {
                "type": "string",
                "description": (
                    "Python code, file path, or URL to submit as a Ray job. "
                    "Required for: run."
                ),
            },
            "dependencies": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Pip packages for the job runtime environment. Used with: run.",
            },
            "env": {
                "type": "object",
                "description": "Environment variables for the job. Used with: run.",
            },
            "timeout": {
                "type": "integer",
                "description": "Job timeout in seconds. Used with: run. Default: 28800 (8h).",
            },
            "job_id": {
                "type": "string",
                "description": "Ray job ID. Required for: logs, cancel.",
            },
        },
        "required": ["operation"],
    },
}
```

- [ ] **Step 4: Implement ray_jobs_tool.py — helper functions**

Append to `agent/tools/ray_jobs_tool.py`:

```python
def _get_job_client(dashboard_url: str):
    """Create a Ray JobSubmissionClient for the given dashboard URL."""
    from ray.job_submission import JobSubmissionClient

    return JobSubmissionClient(dashboard_url)


def _resolve_dashboard_url(cluster_name: str, namespace: str) -> str | None:
    """Get the Ray dashboard URL for a named cluster."""
    info = cluster_status(name=cluster_name, namespace=namespace)
    if "error" in info:
        return None
    return info.get("dashboard_url")


async def _stream_job_logs(
    client,
    job_id: str,
    log_callback: Callable[[str], Awaitable[None]] | None = None,
) -> tuple[str, list[str]]:
    """Stream job logs until completion. Returns (final_status, all_logs)."""
    from ray.job_submission import JobStatus

    all_logs = []
    terminal_states = {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.STOPPED}
    max_retries = 100
    retry_delay = 5

    for _ in range(max_retries):
        try:
            logs = await asyncio.to_thread(client.get_job_logs, job_id)
            new_lines = logs.strip().split("\n") if logs.strip() else []
            for line in new_lines[len(all_logs):]:
                clean = _strip_ansi(line)
                all_logs.append(clean)
                if log_callback:
                    await log_callback(clean)

            status = await asyncio.to_thread(client.get_job_status, job_id)
            if status in terminal_states:
                return status.value, all_logs

            await asyncio.sleep(3)

        except Exception as e:
            logger.warning("Log streaming interrupted: %s — retrying in %ds", e, retry_delay)
            await asyncio.sleep(retry_delay)

    return "TIMEOUT", all_logs
```

- [ ] **Step 5: Implement ray_jobs_tool.py — RayJobsTool class**

Append to `agent/tools/ray_jobs_tool.py`:

```python
class RayJobsTool:
    """Tool for managing Ray clusters and jobs on OpenShift AI."""

    def __init__(
        self,
        ray_config: RayConfig | None = None,
        log_callback: Callable[[str], Awaitable[None]] | None = None,
        session: Any = None,
        tool_call_id: str | None = None,
    ):
        self.config = ray_config or RayConfig()
        self.log_callback = log_callback
        self.session = session
        self.tool_call_id = tool_call_id

    async def execute(self, params: dict[str, Any]) -> ToolResult:
        """Execute the specified operation."""
        operation = params.get("operation")
        if not operation:
            return {
                "formatted": (
                    "Error: 'operation' parameter is required.\n\n"
                    "Available operations: cluster up, cluster down, cluster status, "
                    "cluster list, run, ps, logs, cancel, profiles"
                ),
                "totalResults": 0,
                "resultsShared": 0,
                "isError": True,
            }

        operation = operation.lower()

        try:
            if operation == "cluster up":
                return await self._cluster_up(params)
            elif operation == "cluster down":
                return await self._cluster_down(params)
            elif operation == "cluster status":
                return await self._cluster_status(params)
            elif operation == "cluster list":
                return await self._cluster_list(params)
            elif operation == "run":
                return await self._run_job(params)
            elif operation == "ps":
                return await self._list_jobs(params)
            elif operation == "logs":
                return await self._get_logs(params)
            elif operation == "cancel":
                return await self._cancel_job(params)
            elif operation == "profiles":
                return await self._list_profiles(params)
            else:
                return {
                    "formatted": (
                        f'Unknown operation: "{operation}"\n\n'
                        "Available: cluster up, cluster down, cluster status, "
                        "cluster list, run, ps, logs, cancel, profiles"
                    ),
                    "totalResults": 0,
                    "resultsShared": 0,
                    "isError": True,
                }
        except Exception as e:
            return {
                "formatted": f"Error executing {operation}: {e}",
                "totalResults": 0,
                "resultsShared": 0,
                "isError": True,
            }

    async def _cluster_up(self, params: dict) -> ToolResult:
        name = params.get("name")
        if not name:
            return {"formatted": "Error: 'name' is required for cluster up.", "isError": True}

        num_workers = params.get("num_workers", self.config.default_num_workers)
        hardware_profile = params.get("hardware_profile", "")
        image = params.get("image") or self.config.image
        gpu_per_worker = self.config.default_gpu_per_worker

        result = await asyncio.to_thread(
            cluster_up,
            name=name,
            namespace=self.config.namespace,
            num_workers=num_workers,
            hardware_profile=hardware_profile,
            image=image,
            gpu_per_worker=gpu_per_worker,
        )

        if "error" in result:
            return {"formatted": f"Error: {result['error']}", "isError": True}

        return {
            "formatted": (
                f"RayCluster **{name}** is ready.\n"
                f"- Workers: {num_workers}\n"
                f"- Hardware profile: {hardware_profile}\n"
                f"- Dashboard: {result.get('dashboard_url', 'N/A')}"
            ),
            "totalResults": 1,
            "resultsShared": 1,
            "isError": False,
        }

    async def _cluster_down(self, params: dict) -> ToolResult:
        name = params.get("name")
        if not name:
            return {"formatted": "Error: 'name' is required for cluster down.", "isError": True}

        result = await asyncio.to_thread(
            cluster_down, name=name, namespace=self.config.namespace
        )
        if "error" in result:
            return {"formatted": f"Error: {result['error']}", "isError": True}

        return {
            "formatted": f"RayCluster **{name}** torn down.",
            "isError": False,
        }

    async def _cluster_status(self, params: dict) -> ToolResult:
        name = params.get("name")
        if not name:
            return {"formatted": "Error: 'name' is required for cluster status.", "isError": True}

        result = await asyncio.to_thread(
            cluster_status, name=name, namespace=self.config.namespace
        )
        if "error" in result:
            return {"formatted": f"Error: {result['error']}", "isError": True}

        return {
            "formatted": (
                f"Cluster **{name}**: {result['status']}\n"
                f"Dashboard: {result.get('dashboard_url', 'N/A')}"
            ),
            "isError": False,
        }

    async def _cluster_list(self, params: dict) -> ToolResult:
        clusters = await asyncio.to_thread(
            cluster_list, namespace=self.config.namespace
        )
        formatted = format_cluster_list(clusters)
        return {"formatted": formatted, "isError": False}

    async def _list_profiles(self, params: dict) -> ToolResult:
        profiles = await asyncio.to_thread(list_hardware_profiles)
        formatted = format_profiles_table(profiles)
        return {"formatted": formatted, "isError": False}

    async def _run_job(self, params: dict) -> ToolResult:
        cluster_name = params.get("cluster_name")
        if not cluster_name:
            return {
                "formatted": "Error: 'cluster_name' is required for run. Specify which cluster to submit to.",
                "isError": True,
            }

        script = params.get("script", "")
        if not script:
            return {"formatted": "Error: 'script' is required for run.", "isError": True}

        dashboard_url = _resolve_dashboard_url(cluster_name, self.config.namespace)
        if not dashboard_url:
            return {
                "formatted": f"Error: Could not find dashboard URL for cluster '{cluster_name}'.",
                "isError": True,
            }

        try:
            client = _get_job_client(dashboard_url)
        except Exception as e:
            return {"formatted": f"Error connecting to Ray cluster: {e}", "isError": True}

        runtime_env: dict[str, Any] = {}
        deps = params.get("dependencies")
        if deps:
            runtime_env["pip"] = deps
        env_vars = params.get("env")
        if env_vars:
            runtime_env["env_vars"] = env_vars

        entrypoint = script if "\n" not in script else None
        submission_kwargs: dict[str, Any] = {"runtime_env": runtime_env}

        if entrypoint:
            submission_kwargs["entrypoint"] = f"python {entrypoint}"
        else:
            submission_kwargs["entrypoint"] = "python script.py"
            runtime_env["working_dir"] = "."
            # Write inline script as a temp file via runtime_env
            import tempfile, os
            tmpdir = tempfile.mkdtemp()
            script_path = os.path.join(tmpdir, "script.py")
            with open(script_path, "w") as f:
                f.write(script)
            runtime_env["working_dir"] = tmpdir

        try:
            job_id = await asyncio.to_thread(client.submit_job, **submission_kwargs)
        except Exception as e:
            return {"formatted": f"Error submitting job: {e}", "isError": True}

        # Track job ID for interrupt cleanup
        tracking_id = f"{job_id}@{dashboard_url}"
        if self.session:
            self.session._running_ray_job_ids.add(tracking_id)

        if self.session:
            await self.session.send_event(
                Event(
                    event_type="tool_state_change",
                    data={
                        "tool": "ray_jobs",
                        "tool_call_id": self.tool_call_id,
                        "state": "running",
                        "job_id": job_id,
                    },
                )
            )

        final_status, logs = await _stream_job_logs(
            client, job_id, log_callback=self.log_callback
        )

        # Remove from tracking
        if self.session:
            self.session._running_ray_job_ids.discard(tracking_id)
            await self.session.send_event(
                Event(
                    event_type="tool_state_change",
                    data={
                        "tool": "ray_jobs",
                        "tool_call_id": self.tool_call_id,
                        "state": "completed" if final_status == "SUCCEEDED" else "failed",
                        "job_id": job_id,
                    },
                )
            )

        tail_logs = logs[-50:] if len(logs) > 50 else logs
        log_text = "\n".join(tail_logs)

        return {
            "formatted": (
                f"Ray job **{job_id}** on cluster **{cluster_name}**: {final_status}\n\n"
                f"```\n{log_text}\n```"
            ),
            "isError": final_status != "SUCCEEDED",
        }

    async def _list_jobs(self, params: dict) -> ToolResult:
        cluster_name = params.get("cluster_name")
        namespace = self.config.namespace

        if cluster_name:
            dashboard_url = _resolve_dashboard_url(cluster_name, namespace)
            if not dashboard_url:
                return {
                    "formatted": f"Error: Cannot find cluster '{cluster_name}'.",
                    "isError": True,
                }
            try:
                client = _get_job_client(dashboard_url)
                jobs = await asyncio.to_thread(client.list_jobs)
            except Exception as e:
                return {"formatted": f"Error listing jobs: {e}", "isError": True}

            if not jobs:
                return {"formatted": "No jobs found.", "isError": False}

            lines = ["| Job ID | Status | Submission Time |"]
            lines.append("|--------|--------|-----------------|")
            for j in jobs:
                lines.append(
                    f"| {j.submission_id} | {j.status.value} | "
                    f"{getattr(j, 'start_time', 'N/A')} |"
                )
            return {"formatted": "\n".join(lines), "isError": False}

        return {
            "formatted": "Provide 'cluster_name' to list jobs on a specific cluster.",
            "isError": True,
        }

    async def _get_logs(self, params: dict) -> ToolResult:
        job_id = params.get("job_id")
        if not job_id:
            return {"formatted": "Error: 'job_id' is required for logs.", "isError": True}

        # Extract dashboard URL from tracking IDs if available
        dashboard_url = None
        if self.session:
            for tid in self.session._running_ray_job_ids:
                if tid.startswith(job_id + "@"):
                    dashboard_url = tid.split("@", 1)[1]
                    break

        cluster_name = params.get("cluster_name")
        if not dashboard_url and cluster_name:
            dashboard_url = _resolve_dashboard_url(cluster_name, self.config.namespace)

        if not dashboard_url:
            return {
                "formatted": "Error: Cannot determine dashboard URL. Provide 'cluster_name'.",
                "isError": True,
            }

        try:
            client = _get_job_client(dashboard_url)
            logs = await asyncio.to_thread(client.get_job_logs, job_id)
            clean = _strip_ansi(logs) if logs else "No logs available."
            return {"formatted": f"```\n{clean}\n```", "isError": False}
        except Exception as e:
            return {"formatted": f"Error fetching logs: {e}", "isError": True}

    async def _cancel_job(self, params: dict) -> ToolResult:
        job_id = params.get("job_id")
        if not job_id:
            return {"formatted": "Error: 'job_id' is required for cancel.", "isError": True}

        dashboard_url = None
        if self.session:
            for tid in list(self.session._running_ray_job_ids):
                if tid.startswith(job_id + "@"):
                    dashboard_url = tid.split("@", 1)[1]
                    break

        cluster_name = params.get("cluster_name")
        if not dashboard_url and cluster_name:
            dashboard_url = _resolve_dashboard_url(cluster_name, self.config.namespace)

        if not dashboard_url:
            return {
                "formatted": "Error: Cannot determine dashboard URL. Provide 'cluster_name'.",
                "isError": True,
            }

        try:
            client = _get_job_client(dashboard_url)
            await asyncio.to_thread(client.stop_job, job_id)
            if self.session:
                self.session._running_ray_job_ids.discard(f"{job_id}@{dashboard_url}")
            return {"formatted": f"Job **{job_id}** cancelled.", "isError": False}
        except Exception as e:
            return {"formatted": f"Error cancelling job: {e}", "isError": True}
```

- [ ] **Step 6: Implement ray_jobs_tool.py — handler function**

Append to `agent/tools/ray_jobs_tool.py`:

```python
async def ray_jobs_handler(
    arguments: dict[str, Any],
    session: Any = None,
    tool_call_id: str | None = None,
) -> tuple[str, bool]:
    """Handler for agent tool router."""
    try:

        async def log_callback(log: str):
            if session:
                await session.send_event(
                    Event(event_type="tool_log", data={"tool": "ray_jobs", "log": log})
                )

        ray_config = None
        if session and hasattr(session, "config") and session.config:
            ray_config = getattr(session.config, "ray", None)

        tool = RayJobsTool(
            ray_config=ray_config,
            log_callback=log_callback if session else None,
            session=session,
            tool_call_id=tool_call_id,
        )
        result = await tool.execute(arguments)
        return result["formatted"], not result.get("isError", False)
    except Exception as e:
        return f"Error executing Ray Jobs tool: {e}", False
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `python -m pytest tests/test_ray_jobs_tool.py -v`
Expected: PASS

- [ ] **Step 8: Commit**

```bash
git add agent/tools/ray_jobs_tool.py tests/test_ray_jobs_tool.py
git commit -m "feat: add ray_jobs tool class, spec, and handler"
```

---

### Task 7: Tool Registration

**Files:**
- Modify: `agent/core/tools.py:48,65,282-364`

- [ ] **Step 1: Write failing test for ray_jobs registration**

```python
# tests/test_ray_registration.py
from unittest.mock import patch

from agent.core.tools import create_builtin_tools


class TestRayJobsRegistration:
    def test_ray_jobs_in_builtin_tools(self):
        tools = create_builtin_tools()
        tool_names = [t.name for t in tools]
        assert "ray_jobs" in tool_names

    def test_ray_jobs_has_handler(self):
        tools = create_builtin_tools()
        ray_tool = next(t for t in tools if t.name == "ray_jobs")
        assert ray_tool.handler is not None

    def test_ray_jobs_not_in_blocked_list(self):
        from agent.core.tools import NOT_ALLOWED_TOOL_NAMES
        assert "ray_jobs" not in NOT_ALLOWED_TOOL_NAMES
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ray_registration.py -v`
Expected: FAIL — `ray_jobs` not found in builtin tools

- [ ] **Step 3: Register ray_jobs in tools.py**

In `agent/core/tools.py`, add the import after line 48:

```python
from agent.tools.ray_jobs_tool import RAY_JOBS_TOOL_SPEC, ray_jobs_handler
```

In `create_builtin_tools()`, add after the `hf_jobs` ToolSpec (after line 332):

```python
        ToolSpec(
            name=RAY_JOBS_TOOL_SPEC["name"],
            description=RAY_JOBS_TOOL_SPEC["description"],
            parameters=RAY_JOBS_TOOL_SPEC["parameters"],
            handler=ray_jobs_handler,
        ),
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_ray_registration.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add agent/core/tools.py tests/test_ray_registration.py
git commit -m "feat: register ray_jobs tool in tool router"
```

---

### Task 8: System Prompt — Ray Workflow Instructions

**Files:**
- Modify: `agent/prompts/system_prompt_v3.yaml`

- [ ] **Step 1: Add Ray section to system prompt**

In `agent/prompts/system_prompt_v3.yaml`, add after the existing tool usage section (after line 166), before the closing of the system_prompt block:

```yaml

  # Ray training backend

  When the user asks for Ray, distributed training, or targeting their own infrastructure / OpenShift AI, use the `ray_jobs` tool instead of `hf_jobs`. If unclear which backend, ask.

  Ray workflow:
  1. Check available hardware profiles: ray_jobs({"operation": "profiles"})
  2. Check if a suitable cluster already exists: ray_jobs({"operation": "cluster list"})
  3. If no cluster, create one: ray_jobs({"operation": "cluster up", "name": "...", "num_workers": 2, "hardware_profile": "..."})
  4. Submit training job: ray_jobs({"operation": "run", "cluster_name": "...", "script": "...", "dependencies": [...]})
  5. Monitor: ray_jobs({"operation": "ps", "cluster_name": "..."}), ray_jobs({"operation": "logs", "job_id": "..."})
  6. Tear down cluster when done — only if you created it. Never tear down pre-existing clusters.

  The same training best practices apply to Ray jobs: research first, validate dataset format, include push_to_hub=True, set appropriate timeouts.
```

- [ ] **Step 2: Verify the YAML is valid**

Run: `python -c "import yaml; yaml.safe_load(open('agent/prompts/system_prompt_v3.yaml'))" && echo "YAML valid"`
Expected: "YAML valid"

- [ ] **Step 3: Commit**

```bash
git add agent/prompts/system_prompt_v3.yaml
git commit -m "feat: add Ray workflow instructions to system prompt"
```

---

### Task 9: Integration Test — Full Tool Flow

**Files:**
- Create: `tests/test_ray_integration.py`

- [ ] **Step 1: Write integration test covering the full flow**

```python
# tests/test_ray_integration.py
"""Integration tests for the ray_jobs tool — end-to-end through the handler."""
import asyncio
import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from agent.config import Config, RayConfig
from agent.core.session import Session
from agent.tools.ray_jobs_tool import ray_jobs_handler


class TestRayJobsIntegration:
    def _make_session(self, ray_config=None):
        queue = asyncio.Queue()
        config = Config(
            model_name="anthropic/claude-opus-4-6",
            ray=ray_config or RayConfig(namespace="test-ns"),
        )
        router = MagicMock()
        router.get_tool_specs_for_llm.return_value = []
        session = Session(event_queue=queue, config=config, tool_router=router)
        session.send_event = AsyncMock()
        return session

    @pytest.mark.asyncio
    async def test_profiles_through_handler(self):
        session = self._make_session()
        with patch(
            "agent.tools.ray_jobs_tool.list_hardware_profiles",
            return_value=[
                {
                    "name": "a100",
                    "display_name": "NVIDIA A100",
                    "description": "80GB GPU",
                    "node_resources": [],
                }
            ],
        ):
            result, success = await ray_jobs_handler(
                {"operation": "profiles"}, session=session
            )
            assert success
            assert "a100" in result

    @pytest.mark.asyncio
    async def test_cluster_list_through_handler(self):
        session = self._make_session()
        with patch("agent.tools.ray_jobs_tool.cluster_list", return_value=[]):
            result, success = await ray_jobs_handler(
                {"operation": "cluster list"}, session=session
            )
            assert success

    @pytest.mark.asyncio
    async def test_cluster_up_through_handler(self):
        session = self._make_session()
        with patch(
            "agent.tools.ray_jobs_tool.cluster_up",
            return_value={
                "name": "my-cluster",
                "status": "ready",
                "dashboard_url": "http://ray:8265",
                "namespace": "test-ns",
                "num_workers": 2,
                "hardware_profile": "a100",
            },
        ):
            result, success = await ray_jobs_handler(
                {
                    "operation": "cluster up",
                    "name": "my-cluster",
                    "num_workers": 2,
                    "hardware_profile": "a100",
                },
                session=session,
            )
            assert success
            assert "my-cluster" in result
            assert "ready" in result.lower()

    @pytest.mark.asyncio
    async def test_run_through_handler(self):
        session = self._make_session()
        mock_client = MagicMock()
        mock_client.submit_job.return_value = "raysubmit_test123"

        with patch(
            "agent.tools.ray_jobs_tool.cluster_status",
            return_value={
                "name": "my-cluster",
                "status": "ready",
                "dashboard_url": "http://ray:8265",
            },
        ):
            with patch(
                "agent.tools.ray_jobs_tool._get_job_client",
                return_value=mock_client,
            ):
                with patch(
                    "agent.tools.ray_jobs_tool._stream_job_logs",
                    new_callable=AsyncMock,
                    return_value=("SUCCEEDED", ["Training complete"]),
                ):
                    result, success = await ray_jobs_handler(
                        {
                            "operation": "run",
                            "cluster_name": "my-cluster",
                            "script": "print('train')",
                            "dependencies": ["torch", "transformers"],
                        },
                        session=session,
                    )
                    assert success
                    assert "raysubmit_test123" in result

    @pytest.mark.asyncio
    async def test_cluster_down_through_handler(self):
        session = self._make_session()
        with patch(
            "agent.tools.ray_jobs_tool.cluster_down",
            return_value={"name": "my-cluster", "status": "torn_down"},
        ):
            result, success = await ray_jobs_handler(
                {"operation": "cluster down", "name": "my-cluster"},
                session=session,
            )
            assert success
            assert "torn down" in result.lower()

    @pytest.mark.asyncio
    async def test_config_namespace_used(self):
        session = self._make_session(
            ray_config=RayConfig(namespace="custom-ns")
        )
        with patch("agent.tools.ray_jobs_tool.cluster_list") as mock_list:
            mock_list.return_value = []
            await ray_jobs_handler(
                {"operation": "cluster list"}, session=session
            )
            mock_list.assert_called_once_with(namespace="custom-ns")

    @pytest.mark.asyncio
    async def test_no_session_still_works(self):
        with patch(
            "agent.tools.ray_jobs_tool.list_hardware_profiles", return_value=[]
        ):
            result, success = await ray_jobs_handler({"operation": "profiles"})
            assert success

    @pytest.mark.asyncio
    async def test_session_without_ray_config_uses_defaults(self):
        queue = asyncio.Queue()
        config = Config(model_name="anthropic/claude-opus-4-6")
        router = MagicMock()
        router.get_tool_specs_for_llm.return_value = []
        session = Session(event_queue=queue, config=config, tool_router=router)
        session.send_event = AsyncMock()

        with patch(
            "agent.tools.ray_jobs_tool.list_hardware_profiles", return_value=[]
        ):
            result, success = await ray_jobs_handler(
                {"operation": "profiles"}, session=session
            )
            assert success
```

- [ ] **Step 2: Run integration tests**

Run: `python -m pytest tests/test_ray_integration.py -v`
Expected: PASS

- [ ] **Step 3: Run full test suite**

Run: `python -m pytest tests/ -v`
Expected: All tests PASS (including existing vertex_ai tests)

- [ ] **Step 4: Commit**

```bash
git add tests/test_ray_integration.py
git commit -m "test: add ray_jobs integration tests"
```

---

### Task 10: Research Tool — Add ray_jobs to Allowed Tools

**Files:**
- Modify: `agent/tools/research_tool.py:29-41`

The research sub-agent should NOT have access to `ray_jobs` (it's a write tool, not read-only research). No changes needed — `ray_jobs` is not in `RESEARCH_TOOL_NAMES` and shouldn't be. This task is a verification step only.

- [ ] **Step 1: Verify ray_jobs is NOT in research tool names**

Run: `python -c "from agent.tools.research_tool import RESEARCH_TOOL_NAMES; assert 'ray_jobs' not in RESEARCH_TOOL_NAMES; print('Correct: ray_jobs not in research tools')"`
Expected: "Correct: ray_jobs not in research tools"

- [ ] **Step 2: Mark task as verified (no code change needed)**

This is a deliberate no-op. The research sub-agent is read-only and should not have access to ray_jobs.
