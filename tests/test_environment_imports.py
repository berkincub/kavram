import importlib


def test_torch_has_jit_script():
    import torch

    assert hasattr(torch.jit, "script"), (
        f"torch {torch.__version__} is missing torch.jit.script required by torch_geometric"
    )
    assert torch.__version__.startswith(("2.6.", "2.7.", "2.8.", "2.9."))


def test_core_packages_importable():
    modules = [
        "torch",
        "torch_geometric",
        "fastapi",
        "uvicorn",
        "pandas",
        "numpy",
        "scipy",
        "sklearn",
        "networkx",
        "paho.mqtt.client",
        "httpx",
        "kavram",
        "kavram.core.config",
        "kavram.core.protocol",
        "kavram.defender.backend.db",
        "kavram.inference.engine",
        "kavram.inference.mitigator",
        "kavram.governor.governor",
        "kavram.web.server",
    ]
    for mod in modules:
        loaded = importlib.import_module(mod)
        assert loaded is not None
