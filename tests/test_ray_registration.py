from agent.core.tools import create_builtin_tools, NOT_ALLOWED_TOOL_NAMES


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
        assert "ray_jobs" not in NOT_ALLOWED_TOOL_NAMES
