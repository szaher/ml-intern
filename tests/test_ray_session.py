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
