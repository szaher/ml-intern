# Ray Jobs Backend for Training on OpenShift AI

## Goal

Add a `ray_jobs` tool that lets the agent create RayClusters and submit training jobs on OpenShift AI via CodeFlare SDK, as an alternative to the existing HuggingFace jobs backend. Users with OpenShift AI infrastructure can run training on their own GPU clusters instead of HF Spaces.

## Approach

Create a dedicated `ray_jobs` tool that mirrors the architecture of the existing `hf_jobs` tool — a tool class with operation routing, a tool spec for the LLM, and a handler for the tool router. Uses CodeFlare SDK for cluster lifecycle and the Ray Jobs API for job submission. Cluster hardware is selected via OpenShift AI hardware profiles, queried at runtime.

## Architecture

```
User prompt → LLM generates ray_jobs tool call → Approval check
  → Cluster lifecycle (CodeFlare SDK → KubeRay → OpenShift AI)
  → Job submission (Ray Jobs API → RayCluster workers)
  → Log streaming (Ray Jobs API → frontend events)
```

The `ray_jobs` tool is independent of `hf_jobs`. The LLM picks which backend to use based on user intent. Both tools coexist — no changes to the existing HF tool.

## Authentication

Standard Kubernetes authentication:
- `KUBECONFIG` env var or `~/.kube/config` (default)
- Active kube context determines the target cluster
- CodeFlare SDK uses the active context to create/manage RayCluster CRs

No custom auth configuration needed. When CodeFlare SDK adopts kube-authkit in the future, the auth mechanism changes inside the SDK — no changes needed in this tool.

## Configuration

### Optional dependency (`pyproject.toml`)

```toml
ray = [
    "codeflare-sdk>=0.23.0",
]
```

### Config model (`agent/config.py`)

New `RayConfig` Pydantic model added as an optional field on `Config`:

```python
class RayConfig(BaseModel):
    namespace: str = "default"
    image: str | None = None  # None = CodeFlare SDK default
    default_num_workers: int = 1
    default_gpu_per_worker: int = 1

class Config(BaseModel):
    # ... existing fields ...
    ray: RayConfig | None = None
```

When `ray` is `None` in config, the tool still works with CodeFlare SDK defaults. Config is opt-in.

### Config file (`configs/main_agent_config.json`)

```json
{
  "ray": {
    "namespace": "default",
    "image": null,
    "default_num_workers": 1,
    "default_gpu_per_worker": 1
  }
}
```

- `namespace` — Kubernetes namespace for RayCluster CRs
- `image` — Custom container image override. `null` uses CodeFlare SDK default
- `default_num_workers` / `default_gpu_per_worker` — Defaults when the LLM doesn't specify

## Tool Operations

### Tool name: `ray_jobs`

| Operation | Parameters | Approval | Description |
|-----------|-----------|----------|-------------|
| `cluster up` | `name`, `num_workers`, `hardware_profile`, `image` (opt) | Yes | Create a RayCluster via CodeFlare SDK |
| `cluster down` | `name` | Yes | Tear down a RayCluster |
| `cluster status` | `name` | No | Check cluster state (ready/pending/failed) |
| `cluster list` | — | No | List RayClusters in namespace |
| `run` | `cluster_name`, `script`, `dependencies` (opt), `env` (opt), `timeout` (opt) | Yes | Submit training job to a cluster |
| `ps` | `cluster_name` (opt) | No | List jobs |
| `logs` | `job_id` | No | Get job logs |
| `cancel` | `job_id` | No | Cancel a running job |
| `profiles` | — | No | List available OpenShift AI hardware profiles |

### Approval logic

Added to `_needs_approval()` in `agent/core/agent_loop.py`:
- `cluster up` — always requires approval (creates GPU infrastructure)
- `run` — always requires approval (executes code on cluster)
- `cluster down` — always requires approval (destroys infrastructure)
- All other operations — no approval (read-only or non-destructive)

## File Structure

### New files

| File | Responsibility |
|------|----------------|
| `agent/tools/ray_jobs_tool.py` | Tool class, job operations (run/ps/logs/cancel), tool spec, handler |
| `agent/tools/ray_cluster.py` | Cluster lifecycle (up/down/status/list) via CodeFlare SDK |
| `agent/tools/ray_profiles.py` | OpenShift AI hardware profile discovery |

### Modified files

| File | Change |
|------|--------|
| `pyproject.toml` | Add `codeflare-sdk` optional `[ray]` dependency |
| `agent/config.py` | Add `RayConfig` model, optional `ray` field on `Config` |
| `configs/main_agent_config.json` | Add `ray` config block |
| `agent/core/tools.py` | Register `ray_jobs` tool spec and handler |
| `agent/core/agent_loop.py` | Add `ray_jobs` approval logic, Ray job interrupt cleanup |
| `agent/prompts/system_prompt_v3.yaml` | Add Ray workflow instructions |

## Component Details

### Cluster lifecycle (`ray_cluster.py`)

**`cluster_up(name, namespace, num_workers, hardware_profile, image)`:**
1. Build a `ClusterConfiguration` with the given parameters
2. Call `Cluster(config).up()`
3. Call `cluster.wait_ready(timeout=300)` — poll until ready or timeout
4. Return cluster status including Ray dashboard URL

**`cluster_down(name, namespace)`:**
1. Get cluster by name via `Cluster.get(name, namespace)`
2. Call `cluster.down()`
3. Confirm teardown

**`cluster_status(name, namespace)`:**
1. Get cluster by name, return state (ready/pending/failed/unknown), worker count, dashboard URL

**`cluster_list(namespace)`:**
1. Call `list_all_clusters(namespace)` from CodeFlare SDK
2. Return formatted table (name, status, workers, age)

**`list_profiles()`:**
1. Query OpenShift AI for available hardware profiles via the Kubernetes API — hardware profiles are stored as `HardwareProfile` custom resources in the OpenShift AI namespace. Use the Kubernetes client (from the active kubeconfig) to list them.
2. Return formatted list (name, GPU type, GPU count, memory)

**Error handling:** If kubeconfig is unreachable or CodeFlare SDK isn't installed, return a clear error message with install instructions — don't raise a traceback.

### Job operations (`ray_jobs_tool.py`)

**Tool class:** `RayJobsTool` — mirrors `HfJobsTool` structure.

```python
class RayJobsTool:
    def __init__(self, config, session, tool_call_id):
        ...
    async def execute(self, params) -> ToolResult:
        # Routes to cluster or job operations
```

**`run`:**
1. Resolve script (inline code, file path, or URL — same logic as HF jobs)
2. Get cluster by name, get Ray client endpoint
3. Build runtime environment with requested dependencies
4. Submit job via Ray Jobs API (`job_client.submit_job()`)
5. Track job ID in `session._running_job_ids`
6. Stream logs in real-time via `job_client.get_job_logs(job_id, follow=True)`
7. Send `tool_state_change` events to frontend (running, completed, failed)
8. Return formatted output with job ID, final status, and logs

**`ps`:**
1. List jobs via Ray Jobs API, optionally filtered by cluster name
2. Return formatted markdown table (job ID, status, cluster, submission time)

**`logs`:**
1. Fetch logs for a job ID via Ray Jobs API
2. Strip ANSI codes, return in code block

**`cancel`:**
1. Call `job_client.stop_job(job_id)`
2. Remove from `session._running_job_ids`

### Log streaming

Same resilient pattern as HF jobs:
- Real-time streaming via `tool_log` events to the frontend
- Retry logic for connection drops (up to 100 retries, 5s delay)
- Terminal states: SUCCEEDED, FAILED, STOPPED

### Interrupt cleanup

The existing `_cleanup_on_cancel()` in `agent_loop.py` iterates `session._running_job_ids`. To distinguish Ray jobs from HF jobs for cancellation, track Ray job IDs in a separate `session._running_ray_job_ids` set. On interrupt, cancel Ray jobs via the Ray Jobs API and HF jobs via the HF API.

### Image resolution (three layers)

1. CodeFlare SDK default (baseline)
2. `ray.image` in config (org-level override)
3. `image` parameter on `cluster up` (per-call override)

Each layer overrides the previous. The LLM only needs to specify `image` when the job requires something special.

### Frontend events

Same event types as HF jobs, with `tool: "ray_jobs"`:
- `tool_state_change` — state transitions (approved, running, completed, failed, cancelled)
- `tool_log` — real-time log lines
- `approval_required` — tool calls needing user approval

### Tool registration (`agent/core/tools.py`)

Register alongside `hf_jobs`:
```python
ToolSpec(
    name=RAY_JOBS_TOOL_SPEC["name"],
    description=RAY_JOBS_TOOL_SPEC["description"],
    parameters=RAY_JOBS_TOOL_SPEC["parameters"],
    handler=ray_jobs_handler,
),
```

## System Prompt Additions

Add a Ray section to `system_prompt_v3.yaml`:

**When to use Ray vs HF:**
- Use `ray_jobs` when the user asks for Ray, distributed training, or targeting their own infrastructure / OpenShift AI
- Use `hf_jobs` when targeting HuggingFace infrastructure (default if unspecified)
- If unclear, ask the user which backend to use

**Ray workflow:**
1. Check available hardware profiles via `profiles`
2. Check if a suitable cluster already exists via `cluster list`
3. If no cluster, create one via `cluster up` with appropriate hardware profile
4. Submit training job via `run`
5. Monitor with `ps` and `logs`
6. Tear down cluster when done (only if the agent created it — don't tear down pre-existing clusters)

**Same training best practices apply** — research first, validate dataset format, include `push_to_hub=True`, appropriate timeouts.

## Not in scope

- Scheduled Ray jobs (Ray handles scheduling differently)
- Multi-cluster job distribution
- Ray Serve / inference endpoints
- Auto-scaling policies (use OpenShift AI defaults)
- kube-authkit integration (future — changes inside CodeFlare SDK, not this tool)
