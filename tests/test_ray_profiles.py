from unittest.mock import patch, MagicMock
import sys

from agent.tools.ray_profiles import list_hardware_profiles, format_profiles_table


class TestListHardwareProfiles:
    @patch("agent.tools.ray_profiles._get_k8s_custom_api")
    @patch.dict(sys.modules, {"kubernetes": MagicMock(), "kubernetes.client": MagicMock(), "kubernetes.config": MagicMock()})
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
    @patch.dict(sys.modules, {"kubernetes": MagicMock(), "kubernetes.client": MagicMock(), "kubernetes.config": MagicMock()})
    def test_returns_empty_list_when_no_profiles(self, mock_api):
        mock_api.return_value.list_namespaced_custom_object.return_value = {"items": []}
        result = list_hardware_profiles()
        assert result == []

    @patch("agent.tools.ray_profiles._get_k8s_custom_api")
    @patch.dict(sys.modules, {"kubernetes": MagicMock(), "kubernetes.client": MagicMock(), "kubernetes.config": MagicMock()})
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
