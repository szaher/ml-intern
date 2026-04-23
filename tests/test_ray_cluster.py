from unittest.mock import patch, MagicMock
import pytest

from agent.tools.ray_cluster import (
    cluster_up,
    cluster_down,
    cluster_status,
    cluster_list,
    format_cluster_list,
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
        mock_cluster.cluster_dashboard_uri.return_value = "http://ray-dashboard:8265"
        mock_get.return_value = mock_cluster

        result = cluster_up(
            name="train-cluster",
            namespace="ml-training",
            num_workers=2,
            hardware_profile="nvidia-gpu-a100",
        )
        assert result["name"] == "train-cluster"
        assert result["status"] == "ready"
        assert result["dashboard_url"] == "http://ray-dashboard:8265"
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
        mock_cluster.status.return_value = "Ready"
        mock_cluster.cluster_dashboard_uri.return_value = "http://ray:8265"
        mock_get.return_value = mock_cluster

        result = cluster_status(name="train-cluster", namespace="default")
        assert result["name"] == "train-cluster"
        assert "status" in result
        assert result["dashboard_url"] == "http://ray:8265"


class TestClusterList:
    @patch("agent.tools.ray_cluster._list_all_clusters")
    def test_returns_formatted_list(self, mock_list):
        mock_cluster = MagicMock()
        mock_cluster.name = "cluster-a"
        mock_cluster.status.return_value = "Ready"
        mock_cluster.num_workers = 2
        mock_list.return_value = [mock_cluster]
        result = cluster_list(namespace="default")
        assert isinstance(result, list)
        assert len(result) == 1
        assert result[0]["name"] == "cluster-a"

    @patch("agent.tools.ray_cluster._list_all_clusters")
    def test_returns_empty_list(self, mock_list):
        mock_list.return_value = []
        result = cluster_list(namespace="default")
        assert result == []

    @patch("agent.tools.ray_cluster._list_all_clusters")
    def test_returns_error_when_codeflare_not_installed(self, mock_list):
        mock_list.side_effect = ImportError("No module named 'codeflare_sdk'")
        result = cluster_list(namespace="default")
        assert isinstance(result, list)
        assert len(result) == 1
        assert "error" in result[0]


class TestFormatClusterList:
    def test_formats_clusters(self):
        clusters = [{"name": "c1", "status": "Ready", "num_workers": 2}]
        table = format_cluster_list(clusters)
        assert "c1" in table
        assert "Ready" in table

    def test_formats_empty(self):
        table = format_cluster_list([])
        assert "No RayClusters" in table

    def test_formats_error(self):
        table = format_cluster_list([{"error": "not installed"}])
        assert "not installed" in table
