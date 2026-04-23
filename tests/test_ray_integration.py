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

    @pytest.mark.anyio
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

    @pytest.mark.anyio
    async def test_cluster_list_through_handler(self):
        session = self._make_session()
        with patch("agent.tools.ray_jobs_tool.cluster_list", return_value=[]):
            result, success = await ray_jobs_handler(
                {"operation": "cluster list"}, session=session
            )
            assert success

    @pytest.mark.anyio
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

    @pytest.mark.anyio
    async def test_run_through_handler(self):
        session = self._make_session()
        mock_client = MagicMock()
        mock_client.submit_job.return_value = "raysubmit_test123"

        with patch(
            "agent.tools.ray_jobs_tool._resolve_dashboard_url",
            return_value="http://ray:8265",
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

    @pytest.mark.anyio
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

    @pytest.mark.anyio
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

    @pytest.mark.anyio
    async def test_no_session_still_works(self):
        with patch(
            "agent.tools.ray_jobs_tool.list_hardware_profiles", return_value=[]
        ):
            result, success = await ray_jobs_handler({"operation": "profiles"})
            assert success

    @pytest.mark.anyio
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
