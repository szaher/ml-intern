import asyncio
import pytest
from unittest.mock import patch, MagicMock, AsyncMock

from agent.core.agent_loop import _needs_approval, _cleanup_on_cancel
from agent.core.session import Session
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


class TestRayCleanupOnCancel:
    @pytest.mark.anyio
    async def test_cancels_running_ray_jobs(self):
        queue = asyncio.Queue()
        config = Config(model_name="anthropic/claude-opus-4-6")
        router = MagicMock()
        router.get_tool_specs_for_llm.return_value = []
        session = Session(event_queue=queue, config=config, tool_router=router)
        session._running_ray_job_ids.add("raysubmit_abc123@http://dash:8265")

        with patch("agent.core.agent_loop._cancel_ray_jobs", new_callable=AsyncMock) as mock_cancel:
            await _cleanup_on_cancel(session)
            mock_cancel.assert_called_once_with(session)

    @pytest.mark.anyio
    async def test_cleanup_works_with_no_ray_jobs(self):
        queue = asyncio.Queue()
        config = Config(model_name="anthropic/claude-opus-4-6")
        router = MagicMock()
        router.get_tool_specs_for_llm.return_value = []
        session = Session(event_queue=queue, config=config, tool_router=router)

        with patch("agent.core.agent_loop._cancel_ray_jobs", new_callable=AsyncMock) as mock_cancel:
            await _cleanup_on_cancel(session)
            mock_cancel.assert_called_once_with(session)
