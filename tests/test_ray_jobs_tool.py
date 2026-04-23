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
    @pytest.mark.anyio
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

    @pytest.mark.anyio
    async def test_routes_cluster_down(self):
        tool = RayJobsTool(ray_config=RayConfig())
        with patch("agent.tools.ray_jobs_tool.cluster_down") as mock:
            mock.return_value = {"name": "c1", "status": "torn_down"}
            result = await tool.execute({
                "operation": "cluster down",
                "name": "c1",
            })
            assert not result.get("isError")

    @pytest.mark.anyio
    async def test_routes_cluster_status(self):
        tool = RayJobsTool(ray_config=RayConfig())
        with patch("agent.tools.ray_jobs_tool.cluster_status") as mock:
            mock.return_value = {"name": "c1", "status": "ready", "dashboard_url": "http://x"}
            result = await tool.execute({
                "operation": "cluster status",
                "name": "c1",
            })
            assert not result.get("isError")

    @pytest.mark.anyio
    async def test_routes_cluster_list(self):
        tool = RayJobsTool(ray_config=RayConfig())
        with patch("agent.tools.ray_jobs_tool.cluster_list") as mock:
            mock.return_value = []
            result = await tool.execute({"operation": "cluster list"})
            assert not result.get("isError")

    @pytest.mark.anyio
    async def test_routes_profiles(self):
        tool = RayJobsTool(ray_config=RayConfig())
        with patch("agent.tools.ray_jobs_tool.list_hardware_profiles") as mock:
            mock.return_value = []
            result = await tool.execute({"operation": "profiles"})
            assert not result.get("isError")

    @pytest.mark.anyio
    async def test_unknown_operation_returns_error(self):
        tool = RayJobsTool(ray_config=RayConfig())
        result = await tool.execute({"operation": "nope"})
        assert result.get("isError")

    @pytest.mark.anyio
    async def test_missing_operation_returns_error(self):
        tool = RayJobsTool(ray_config=RayConfig())
        result = await tool.execute({})
        assert result.get("isError")


class TestRayJobsToolRun:
    @pytest.mark.anyio
    async def test_run_submits_job(self):
        tool = RayJobsTool(ray_config=RayConfig())
        mock_client = MagicMock()
        mock_client.submit_job.return_value = "raysubmit_abc123"

        with patch("agent.tools.ray_jobs_tool._resolve_dashboard_url", return_value="http://dash:8265"):
            with patch("agent.tools.ray_jobs_tool._get_job_client", return_value=mock_client):
                with patch("agent.tools.ray_jobs_tool._stream_job_logs", new_callable=AsyncMock, return_value=("SUCCEEDED", ["log1"])):
                    result = await tool.execute({
                        "operation": "run",
                        "cluster_name": "c1",
                        "script": "print('hello')",
                    })
                    assert not result.get("isError")
                    mock_client.submit_job.assert_called_once()

    @pytest.mark.anyio
    async def test_run_requires_cluster_name(self):
        tool = RayJobsTool(ray_config=RayConfig())
        result = await tool.execute({
            "operation": "run",
            "script": "print('hello')",
        })
        assert result.get("isError")
        assert "cluster_name" in result["formatted"].lower()

    @pytest.mark.anyio
    async def test_run_requires_script(self):
        tool = RayJobsTool(ray_config=RayConfig())
        result = await tool.execute({
            "operation": "run",
            "cluster_name": "c1",
        })
        assert result.get("isError")
        assert "script" in result["formatted"].lower()


class TestRayJobsHandler:
    @pytest.mark.anyio
    async def test_handler_delegates_to_tool(self):
        mock_session = MagicMock()
        mock_session.config = MagicMock()
        mock_session.config.ray = RayConfig()
        mock_session.send_event = AsyncMock()
        mock_session._running_ray_job_ids = set()

        with patch("agent.tools.ray_jobs_tool.list_hardware_profiles", return_value=[]):
            result_str, success = await ray_jobs_handler(
                {"operation": "profiles"}, session=mock_session
            )
            assert success

    @pytest.mark.anyio
    async def test_handler_works_without_session(self):
        with patch("agent.tools.ray_jobs_tool.list_hardware_profiles", return_value=[]):
            result_str, success = await ray_jobs_handler({"operation": "profiles"})
            assert success

    @pytest.mark.anyio
    async def test_handler_uses_default_config_when_ray_is_none(self):
        mock_session = MagicMock()
        mock_session.config = MagicMock()
        mock_session.config.ray = None
        mock_session.send_event = AsyncMock()
        mock_session._running_ray_job_ids = set()

        with patch("agent.tools.ray_jobs_tool.list_hardware_profiles", return_value=[]):
            result_str, success = await ray_jobs_handler(
                {"operation": "profiles"}, session=mock_session
            )
            assert success
