# tests/test_ray_config.py
from agent.config import RayConfig, Config


class TestRayConfig:
    def test_default_values(self):
        cfg = RayConfig()
        assert cfg.namespace == "default"
        assert cfg.image is None
        assert cfg.default_num_workers == 1
        assert cfg.default_gpu_per_worker == 1

    def test_custom_values(self):
        cfg = RayConfig(
            namespace="ml-training",
            image="quay.io/my-org/ray-train:latest",
            default_num_workers=4,
            default_gpu_per_worker=2,
        )
        assert cfg.namespace == "ml-training"
        assert cfg.image == "quay.io/my-org/ray-train:latest"
        assert cfg.default_num_workers == 4
        assert cfg.default_gpu_per_worker == 2


class TestConfigWithRay:
    def test_config_ray_none_by_default(self):
        cfg = Config(model_name="anthropic/claude-opus-4-6")
        assert cfg.ray is None

    def test_config_with_ray(self):
        cfg = Config(
            model_name="anthropic/claude-opus-4-6",
            ray=RayConfig(namespace="ml-training"),
        )
        assert cfg.ray is not None
        assert cfg.ray.namespace == "ml-training"

    def test_config_with_ray_from_dict(self):
        cfg = Config.model_validate({
            "model_name": "anthropic/claude-opus-4-6",
            "ray": {
                "namespace": "ml-training",
                "image": "quay.io/custom:latest",
                "default_num_workers": 2,
                "default_gpu_per_worker": 1,
            },
        })
        assert cfg.ray.namespace == "ml-training"
        assert cfg.ray.image == "quay.io/custom:latest"
