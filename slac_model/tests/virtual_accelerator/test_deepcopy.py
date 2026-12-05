"""Deep copies keep backend bindings but isolate virtual-accelerator state."""

from copy import deepcopy
from importlib import import_module
import pickle

import pytest


@pytest.mark.parametrize("backend", ["bmad_actions", "torch_actions"])
@pytest.mark.parametrize("kind", ["ScalarVariable", "EnumVariable"])
def test_action_deepcopy(backend, kind):
    pytest.importorskip("lume")
    if backend == "torch_actions":
        pytest.importorskip("lume_torch")
    if backend == "bmad_actions":
        pytest.importorskip("lume_bmad")
    conversion = "cheetah" if backend == "torch_actions" else "bmad"
    pytest.importorskip(f"slac_model.pv_conversion.{conversion}")
    actions = import_module(f"slac_model.virtual_accelerator.{backend}")
    values = {"options": ["off", "on"]} if kind == "EnumVariable" else {}
    variable = getattr(actions, kind)(name="test", element_name="Q1", **values)
    assert variable.get_conversion_module() is import_module(
        f"slac_model.pv_conversion.{conversion}"
    )
    config = variable.model_dump()
    assert "_conversion_module_path" not in config
    assert "_instance_conversion_module" not in config
    restored = type(variable).model_validate(config)
    assert restored.get_conversion_module() is variable.get_conversion_module()
    assert not hasattr(variable, "_instance_conversion_module")
    unpickled = pickle.loads(pickle.dumps(variable))
    assert unpickled.get_conversion_module() is variable.get_conversion_module()
    copied, repeated = deepcopy([variable, variable])
    assert copied is repeated
    assert copied is not variable
    assert copied.get_conversion_module() is variable.get_conversion_module()
    assert copied.model_dump() == variable.model_dump()
    copied.name = "copy"
    assert variable.name == "test"
    if kind == "EnumVariable":
        copied.options.append("unknown")
        assert variable.options == ["off", "on"]
    assert (
        variable.model_copy(deep=True).get_conversion_module()
        is variable.get_conversion_module()
    )


def test_backend_import_failure_has_context(monkeypatch):
    pytest.importorskip("lume")
    from slac_model.virtual_accelerator.bmad_actions import ScalarVariable

    monkeypatch.setattr(
        ScalarVariable, "_conversion_module_path", "missing_backend_for_test"
    )
    variable = ScalarVariable(name="test", element_name="Q1")
    with pytest.raises(
        RuntimeError, match="missing_backend_for_test.*ScalarVariable"
    ) as error:
        variable.get_conversion_module()
    assert isinstance(error.value.__cause__, ImportError)


def test_backend_resolution_is_lazy_and_shared(monkeypatch):
    pytest.importorskip("lume")
    from slac_model.virtual_accelerator import _actions_base
    from slac_model.virtual_accelerator.bmad_actions import ScalarVariable

    calls = []

    def resolve(path):
        calls.append(path)
        return import_module("math")

    monkeypatch.setattr(ScalarVariable, "_conversion_module_path", "test_backend")
    monkeypatch.setattr(_actions_base, "import_module", resolve)
    _actions_base._resolve_conversion_module.cache_clear()
    try:
        first = ScalarVariable(name="first", element_name="Q1")
        second = ScalarVariable(name="second", element_name="Q2")
        assert calls == []
        assert first.get_conversion_module() is second.get_conversion_module()
        assert calls == ["test_backend"]
        assert not hasattr(first, "_instance_conversion_module")
    finally:
        _actions_base._resolve_conversion_module.cache_clear()


@pytest.mark.parametrize("archived", [False, True])
def test_virtual_accelerator_deepcopy(tmp_path, archived):
    # TODO: test copying for different backends

    pytest.importorskip("lume")
    pytest.importorskip("lume_torch")
    pytest.importorskip("lume_cheetah")
    torch = pytest.importorskip("torch")
    cheetah = pytest.importorskip("cheetah")
    from lume_cheetah.model import LUMECheetahModel
    from lume_cheetah.simulator import CheetahSimulator
    from slac_model.virtual_accelerator.torch_actions import QuadrupoleBCTRLVariable

    # Released lume-cheetah creates its internal energy probe in the default dtype.
    dtype = torch.get_default_dtype()
    beam = cheetah.ParticleBeam.from_twiss(
        num_particles=100,
        energy=torch.tensor(100e6, dtype=dtype),
        beta_x=torch.tensor(1.0, dtype=dtype),
        beta_y=torch.tensor(1.0, dtype=dtype),
        emittance_x=torch.tensor(1e-7, dtype=dtype),
        emittance_y=torch.tensor(1e-7, dtype=dtype),
        dtype=dtype,
    )
    simulator = CheetahSimulator(
        segment=cheetah.Segment(
            [
                cheetah.Quadrupole(
                    name="Q1", length=torch.tensor(0.3), k1=torch.tensor(0.5)
                ),
            ]
        ).to(dtype=dtype),
        initial_beam_distribution=beam,
    )
    name = "QUAD:TEST:BCTRL"
    model = LUMECheetahModel(
        simulator,
        [QuadrupoleBCTRLVariable(name=name, element_name="Q1")],
    )
    if archived:
        path = tmp_path / "va.h5"
        model.to_archive(path)
        model = LUMECheetahModel.from_archive(path)
    before = model.get([name])[name].clone()
    copied = deepcopy(model)
    assert copied.simulator is not model.simulator
    original_variable = model.supported_variables[name]
    copied_variable = copied.supported_variables[name]
    assert copied_variable is not original_variable
    assert (
        copied_variable.get_conversion_module()
        is original_variable.get_conversion_module()
    )
    torch.testing.assert_close(copied.get([name])[name], before)
    copied.set({name: before * 1.1})
    torch.testing.assert_close(copied.get([name])[name], before * 1.1)
    torch.testing.assert_close(model.get([name])[name], before)
