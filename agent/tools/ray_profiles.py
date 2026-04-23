"""OpenShift AI hardware profile discovery via Kubernetes API."""

import logging
from typing import Any

logger = logging.getLogger(__name__)

_HW_PROFILE_GROUP = "dashboard.opendatahub.io"
_HW_PROFILE_VERSION = "v1"
_HW_PROFILE_PLURAL = "hardwareprofiles"
_DEFAULT_NAMESPACE = "redhat-ods-applications"


def _get_k8s_custom_api():
    """Load kubeconfig and return a CustomObjectsApi client."""
    from kubernetes import client, config as k8s_config

    try:
        k8s_config.load_kube_config()
    except Exception:
        k8s_config.load_incluster_config()
    return client.CustomObjectsApi()


def list_hardware_profiles(
    namespace: str = _DEFAULT_NAMESPACE,
) -> list[dict[str, Any]]:
    """List available hardware profiles from OpenShift AI."""
    try:
        from kubernetes import client, config as k8s_config  # noqa: F401
    except ImportError:
        return [
            {
                "error": (
                    "kubernetes package not installed. "
                    "Install with: pip install kubernetes"
                )
            }
        ]

    try:
        api = _get_k8s_custom_api()
        response = api.list_namespaced_custom_object(
            group=_HW_PROFILE_GROUP,
            version=_HW_PROFILE_VERSION,
            namespace=namespace,
            plural=_HW_PROFILE_PLURAL,
        )
    except Exception as e:
        logger.warning("Failed to list hardware profiles: %s", e)
        return [{"error": f"Failed to list hardware profiles: {e}"}]

    profiles = []
    for item in response.get("items", []):
        spec = item.get("spec", {})
        profiles.append(
            {
                "name": item["metadata"]["name"],
                "display_name": spec.get(
                    "displayName", item["metadata"]["name"]
                ),
                "description": spec.get("description", ""),
                "node_resources": spec.get("nodeResources", []),
            }
        )
    return profiles


def format_profiles_table(profiles: list[dict[str, Any]]) -> str:
    """Format hardware profiles as a markdown table."""
    if not profiles:
        return "No hardware profiles found in the cluster."

    if len(profiles) == 1 and "error" in profiles[0]:
        return f"Error: {profiles[0]['error']}"

    lines = ["| Name | Display Name | Description | Resources |"]
    lines.append("|------|-------------|-------------|-----------|")
    for p in profiles:
        resources = ", ".join(
            f"{r['name']}: {r.get('limits', r.get('requests', '?'))}"
            for r in p.get("node_resources", [])
        )
        lines.append(
            f"| {p['name']} | {p['display_name']} | {p['description']} | {resources} |"
        )
    return "\n".join(lines)
