"""Ray Jobs tool — cluster lifecycle + job submission on OpenShift AI."""

import asyncio
import logging
import os
import re
import tempfile
from typing import Any, Awaitable, Callable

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

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]|\x1b\].*?\x07")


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

    all_logs: list[str] = []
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

        dashboard_url = await asyncio.to_thread(
            _resolve_dashboard_url, cluster_name, self.config.namespace
        )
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

        tmpdir_obj = None
        if "\n" not in script:
            submission_kwargs: dict[str, Any] = {
                "entrypoint": f"python {script}",
                "runtime_env": runtime_env,
            }
        else:
            tmpdir_obj = tempfile.TemporaryDirectory()
            tmpdir = tmpdir_obj.name
            script_path = os.path.join(tmpdir, "script.py")
            with open(script_path, "w") as f:
                f.write(script)
            runtime_env["working_dir"] = tmpdir
            submission_kwargs = {
                "entrypoint": "python script.py",
                "runtime_env": runtime_env,
            }

        try:
            job_id = await asyncio.to_thread(client.submit_job, **submission_kwargs)
        except Exception as e:
            if tmpdir_obj:
                tmpdir_obj.cleanup()
            return {"formatted": f"Error submitting job: {e}", "isError": True}

        tracking_id = f"{job_id}@{dashboard_url}"
        if self.session:
            self.session._running_ray_job_ids.add(tracking_id)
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

        try:
            final_status, logs = await _stream_job_logs(
                client, job_id, log_callback=self.log_callback
            )
        finally:
            if tmpdir_obj:
                tmpdir_obj.cleanup()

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
        if not cluster_name:
            return {
                "formatted": "Provide 'cluster_name' to list jobs on a specific cluster.",
                "isError": True,
            }

        dashboard_url = await asyncio.to_thread(
            _resolve_dashboard_url, cluster_name, self.config.namespace
        )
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

    async def _get_logs(self, params: dict) -> ToolResult:
        job_id = params.get("job_id")
        if not job_id:
            return {"formatted": "Error: 'job_id' is required for logs.", "isError": True}

        dashboard_url = None
        if self.session:
            for tid in self.session._running_ray_job_ids:
                if tid.startswith(job_id + "@"):
                    dashboard_url = tid.split("@", 1)[1]
                    break

        cluster_name = params.get("cluster_name")
        if not dashboard_url and cluster_name:
            dashboard_url = await asyncio.to_thread(
                _resolve_dashboard_url, cluster_name, self.config.namespace
            )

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
            dashboard_url = await asyncio.to_thread(
                _resolve_dashboard_url, cluster_name, self.config.namespace
            )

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
