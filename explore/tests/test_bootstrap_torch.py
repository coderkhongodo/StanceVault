from types import SimpleNamespace

import pytest

from explore.bootstrap_torch import ensure_torch


@pytest.mark.parametrize("error", [ModuleNotFoundError("torch"), OSError("broken CUDA library")])
def test_missing_or_broken_torch_is_installed_before_validation(error):
    calls = []

    def missing(name):
        raise error

    assert ensure_torch(missing, calls.append, (3, 11))
    assert len(calls) == 1
    assert "torch==2.6.0" in calls[0]
    assert "--force-reinstall" in calls[0]
    assert calls[0][-1] == "https://download.pytorch.org/whl/cu124"


def test_cpu_wheel_is_replaced_but_cuda_wheel_is_preserved_without_driver_probe():
    calls = []
    cpu = SimpleNamespace(__version__="2.6.0+cpu", version=SimpleNamespace(cuda=None))
    assert ensure_torch(lambda name: cpu, calls.append, (3, 12))
    cuda = SimpleNamespace(__version__="2.6.0+cu124", version=SimpleNamespace(cuda="12.4"))
    assert not ensure_torch(lambda name: cuda, calls.append, (3, 12))
    assert len(calls) == 1


def test_unsupported_python_fails_before_import_or_install():
    calls = []
    with pytest.raises(SystemExit, match="Python 3.10-3.12"):
        ensure_torch(calls.append, calls.append, (3, 13))
    assert calls == []
