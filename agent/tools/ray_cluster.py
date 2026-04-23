"""RayCluster lifecycle management via CodeFlare SDK."""

import logging
from typing import Any

logger = logging.getLogger(__name__)

_WAIT_READY_TIMEOUT = 300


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
        image=image or "",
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
