"""Test the virtual accelerator factory against the Bmad backend."""

import re

import pytest

from slac_db import device

pytest.importorskip("pytao")
pytest.importorskip("lume_bmad")

from slac_model.virtual_accelerator import ACCESSOR_MAPPING, factory

# Import HAS_BMAD to skip entire module if Bmad not available
from slac_model.tests.virtual_accelerator.conftest import HAS_BMAD

pytestmark = pytest.mark.skipif(not HAS_BMAD, reason="Bmad not available")

try:
    from lume_bmad.model import LUMEBmadModel
    from slac_model.virtual_accelerator import bmad_actions
except ImportError:
    pass


@pytest.fixture(scope="module")
def simulator(bmad_va):
    """Use the accelerator's simulator so PV expectations match its lattice."""
    return bmad_va.simulator


@pytest.fixture(scope="module")
def database_records(simulator):
    """Return database types and accessor-to-PV mappings for lattice devices."""

    # Normalize split elements and klystron segments independently of the
    # factory helper so its output is not used to construct its own reference.
    # Drop deferred elements (Tao type starts with "@") to match the factory,
    # which does not create variables for hardware that is not installed.
    indices = simulator.lat_list("*", "ele.ix_ele")
    lattice_names = set()
    for name, ix in zip(simulator.lat_list("*", "ele.name"), indices):
        if simulator.ele_head(int(ix))["type"].startswith("@"):
            continue
        lattice_names.add(re.sub(r"^(K\d+_\d+)[A-Z]$", r"\1", name.split("#")[0]))
    return {
        name: (device.get_attribute(name, "device_type"), device.get_all_accessors(name))
        for name in device.get_devices(include_inactive=True, beampath="CU_HXR")
        if name in lattice_names
    }


@pytest.mark.parametrize(
    ("name", "expected_type"),
    [("QM01", "QUAD"), ("BPM10", "BPM"), ("XC08", "XCOR"), ("YC08", "YCOR")],
)
def test_get_device_type_matches_database(name, expected_type):
    """Check representative device types against the database's device table."""
    assert device.get_attribute(name, "device_type") == expected_type
    assert factory.get_device_type(name) == expected_type


def test_get_simulator_device_names(simulator, database_records):
    """Check normalized, unique device names and inclusion of database matches."""
    names = factory.get_simulator_device_names(simulator)

    assert names[0] == "CATHODE"
    assert {"QM01", "BPM10", "XC08", "YC08", "K21_1"} <= set(names)
    assert len(names) == len(set(names))
    assert not {"BEGINNING", "END"} & set(names)
    assert all("#" not in name for name in names)
    assert set(database_records) <= set(names)


def test_get_model_and_variable_classes(simulator):
    """Verify that Tao selects the correct model class and variable classes."""
    from slac_model.virtual_accelerator.backend_utils import (
        get_model_class,
        get_variable_class,
    )
    
    assert get_model_class(simulator) is LUMEBmadModel
    
    # Test that we can get variable classes configured for the simulator.
    # get_variable_class returns a backend class with a declared conversion module path.
    QuadBCTRLSubclass = get_variable_class(simulator, "QuadrupoleBCTRLVariable")
    assert issubclass(QuadBCTRLSubclass, bmad_actions.QuadrupoleBCTRLVariable)
    
    # Verify that instances have the conversion module bound
    var = QuadBCTRLSubclass(name="Q1", element_name="Q1")
    assert var.get_conversion_module() is not None


def test_unsupported_simulator_raises_device_names():
    """Require device name getter to reject unknown backends."""
    with pytest.raises(ValueError, match="Unsupported simulator type"):
        factory.get_simulator_device_names(object())


def test_unsupported_simulator_raises_virtual_accelerator():
    """Require virtual accelerator factory to reject unknown backends."""
    with pytest.raises(ValueError, match="Unsupported simulator type"):
        factory.create_virtual_accelerator(object(), "CU_HXR")


@pytest.mark.parametrize(
    "class_name",
    sorted({name for mapping in ACCESSOR_MAPPING.values() for name in mapping.values()}),
)
def test_accessor_mapping_classes_exist(class_name):
    """Ensure every configured action class is defined in bmad_actions.py."""
    assert hasattr(bmad_actions, class_name), f"Missing action class: {class_name}"


def test_create_virtual_accelerator_matches_database(simulator, database_records, bmad_va, caplog):
    """Compare generated PV variables and readbacks with real CU_HXR Bmad records.

    Expected PV names come from slac-db, while supported accessors and action
    classes follow ACCESSOR_MAPPING. Accessor aliases may share a PV only when
    they refer to the same element and variable class.
    """
    expected = {}
    covered_types = set()
    missing = {}
    for name, (device_type, accessors) in database_records.items():
        mapping = ACCESSOR_MAPPING.get(device_type, {})
        for accessor, class_name in mapping.items():
            if accessor in accessors:
                pv = accessors[accessor]
                assert pv, f"Empty PV for {name}.{accessor}"
                expected_variable = (name, getattr(bmad_actions, class_name))
                if pv in expected:
                    assert expected[pv] == expected_variable, (
                        f"Conflicting accessor aliases for PV: {pv}"
                    )
                expected[pv] = expected_variable
                covered_types.add(device_type)
            else:
                missing.setdefault(name, set()).add(accessor)

    # Prevent an empty or incomplete database match from passing
    assert {"QUAD", "BPM", "XCOR", "YCOR", "SOLE", "TCAV", "LCAV"} <= covered_types
    assert expected, "No supported CU_HXR PVs found in slac-db"

    accelerator = bmad_va

    assert isinstance(accelerator, LUMEBmadModel)
    actual = {
        pv: variable
        for pv, variable in accelerator.supported_variables.items()
        if isinstance(variable, (bmad_actions.ScalarVariable, bmad_actions.EnumVariable))
    }
    assert actual.keys() == expected.keys()
    for pv, (element_name, variable_class) in expected.items():
        variable = actual[pv]
        assert variable.name == pv
        assert variable.element_name == element_name
        assert isinstance(variable, variable_class)

    readings = accelerator.get(list(expected))
    assert readings.keys() == expected.keys()
    
    # The quadrupole readback and control aliases share the same simulated field.
    quad_accessors = database_records["QM01"][1]
    for accessor in ("bact", "bctrl", "bdes", "bcon"):
        pv = quad_accessors[accessor]
        assert actual[pv].read_only is (accessor == "bact")
        assert readings[pv] == pytest.approx(readings[quad_accessors["bctrl"]])
    
    # Tao reports orbit coordinates in meters; BPM PVs expose millimeters.
    bpm_accessors = database_records["BPM10"][1]
    orbit = simulator.ele("BPM10").orbit
    assert readings[bpm_accessors["x"]] == pytest.approx(orbit.x * 1e3)
    assert readings[bpm_accessors["y"]] == pytest.approx(orbit.y * 1e3)



LCAV_EXPECTED_FOR_K21_1 = {
    "KLYS:LI21:11:ENLD":           bmad_actions.KlystronENLDVariable,
    "KLYS:LI21:11:BEAMCODE1_STAT": bmad_actions.KlystronBeamcode1StatVariable,
    "KLYS:LI21:11:BEAMCODE2_STAT": bmad_actions.KlystronBeamcode2StatVariable,
    "KLYS:LI21:11:PHAS":           bmad_actions.KlystronPACTVariable,
    "KLYS:LI21:11:PDES":           bmad_actions.KlystronPDESVariable,
    "ACCL:LI21:1:L1S_PDES_DS0":    bmad_actions.KlystronPDESVariable,
    "ACCL:LI21:1:L1S_PDES_DS1":    bmad_actions.KlystronPDESVariable,
}


def test_lcav_variables_registered_for_k21_1(simulator, bmad_va):
    """K21_1 (an L1 LCAV station) exposes all 7 mapped PVs with correct classes."""
    accelerator = bmad_va

    for pv, expected_class in LCAV_EXPECTED_FOR_K21_1.items():
        assert pv in accelerator.supported_variables, (
            f"LCAV PV missing from supported_variables: {pv}"
        )
        variable = accelerator.supported_variables[pv]
        assert isinstance(variable, expected_class), (
            f"{pv}: got {type(variable).__name__}, expected {expected_class.__name__}"
        )
        assert variable.name == pv


LCAV_LCAVITY_EXPECTED_PDES_PVS = {
    "L0A": ["ACCL:IN20:300:L0A_PDES_DS0", "ACCL:IN20:300:L0A_PDES_DS1"],
    "L0B": ["ACCL:IN20:400:L0B_PDES_DS0", "ACCL:IN20:400:L0B_PDES_DS1"],
}


@pytest.mark.parametrize("device_name", sorted(LCAV_LCAVITY_EXPECTED_PDES_PVS))
def test_lcavity_lcav_pdes_variables_registered_and_readable(
    bmad_va, device_name
):
    """L0A/L0B are LCAV in slac-db but Lcavity in Bmad; PDES PVs still work."""
    for pv in LCAV_LCAVITY_EXPECTED_PDES_PVS[device_name]:
        assert pv in bmad_va.supported_variables, f"missing {pv}"
        variable = bmad_va.supported_variables[pv]
        assert isinstance(variable, bmad_actions.KlystronPDESVariable)
        assert variable.element_name == device_name
        variable._get(bmad_va.simulator)


def test_backend_function_validation_passes_for_valid_variables(simulator):
    """Verify that validation passes for variable classes with all required functions."""
    from slac_model.virtual_accelerator.backend_utils import get_variable_class
    
    # Test a writable variable with get_function and set_function
    quad_cls = get_variable_class(simulator, "QuadrupoleBCTRLVariable")
    quad_var = quad_cls(name="Q1", element_name="QM01")
    assert quad_var.name == "Q1"
    assert quad_var.element_name == "QM01"
    
    # Test a read-only variable with only get_function
    bpm_cls = get_variable_class(simulator, "BPMXVariable")
    bpm_var = bpm_cls(name="BPM1", element_name="BPM10")
    assert bpm_var.name == "BPM1"
    assert bpm_var.element_name == "BPM10"
    
    # Test a readback variable that inherits get_function from parent
    quad_bact_cls = get_variable_class(simulator, "QuadrupoleBACTVariable")
    quad_bact_var = quad_bact_cls(name="QBACT", element_name="QM01")
    assert quad_bact_var.name == "QBACT"
    assert quad_bact_var.element_name == "QM01"


def test_backend_function_validation_fails_for_missing_get_function(simulator):
    """Verify that validation catches missing get_function in conversion module."""
    from slac_model.virtual_accelerator.backend_utils import (
        _validate_backend_functions,
    )
    
    # Create a mock conversion module without required functions
    class MockModuleWithoutGetFunction:
        __name__ = 'mock_module'
        # Missing get_quadrupole_bctrl
    
    mock_module = MockModuleWithoutGetFunction()
    
    # Validation should raise AttributeError for missing get_function
    with pytest.raises(AttributeError, match="get_quadrupole_bctrl.*not found"):
        _validate_backend_functions(
            bmad_actions.QuadrupoleBCTRLVariable,
            mock_module,
            "QuadrupoleBCTRLVariable"
        )


def test_backend_function_validation_fails_for_missing_set_function(simulator):
    """Verify that validation catches missing set_function in conversion module."""
    from slac_model.virtual_accelerator.backend_utils import _validate_backend_functions
    
    # Create a mock conversion module with get_function but missing set_function
    class MockModuleWithoutSetFunction:
        __name__ = 'mock_module'
        def get_quadrupole_bctrl(self, simulator, element_name):
            return 0.0
        # Missing set_quadrupole_bctrl
    
    mock_module = MockModuleWithoutSetFunction()
    
    # Validation should raise AttributeError for missing set_function
    with pytest.raises(AttributeError, match="set_quadrupole_bctrl.*not found"):
        _validate_backend_functions(
            bmad_actions.QuadrupoleBCTRLVariable,
            mock_module,
            "QuadrupoleBCTRLVariable"
        )


def test_backend_function_validation_skips_none_functions():
    """Verify that validation skips fields with None defaults (read-only variables)."""
    from slac_model.virtual_accelerator.backend_utils import _validate_backend_functions
    
    # Create a mock conversion module without any functions
    class MockModuleEmpty:
        __name__ = 'mock_module'
    
    mock_module = MockModuleEmpty()
    
    # DummyEnumVariable has no get/set functions defined (uses custom _get/_set)
    # Validation should not raise an error since default is None
    _validate_backend_functions(
        bmad_actions.DummyEnumVariable,
        mock_module,
        "DummyEnumVariable"
    )
    # If we got here without raising, the test passed


def test_get_variable_class_validates_before_creating_subclass(simulator):
    """Verify that validation happens before backend-specific subclass creation."""
    from slac_model.virtual_accelerator.backend_utils import get_variable_class
    
    # Mock a bad simulator with invalid conversion module
    class MockSimulator:
        pass
    
    # This should fail at validation stage (unsupported simulator)
    with pytest.raises(ValueError, match="Unsupported simulator type"):
        get_variable_class(MockSimulator(), "QuadrupoleBCTRLVariable")


def test_get_variable_class_fails_for_nonexistent_variable_class(simulator):
    """Verify that non-existent variable classes are rejected."""
    from slac_model.virtual_accelerator.backend_utils import get_variable_class
    
    with pytest.raises(AttributeError, match="not found.*actions"):
        get_variable_class(simulator, "NonExistentVariableClass")


def test_factory_skips_actions_with_validation_failures(simulator, caplog):
    """Verify that factory gracefully skips actions when validation fails.
    
    When a variable class has missing backend functions, the factory logs a
    warning and continues creating other variables instead of failing entirely.
    """
    from unittest.mock import patch, MagicMock
    
    # Patch get_variable_class in the factory module to simulate a validation failure
    with patch("slac_model.virtual_accelerator.factory.get_variable_class") as mock_get_cls:
        # Store the original function for real calls
        from slac_model.virtual_accelerator.backend_utils import get_variable_class as real_get_cls
        
        # Make it raise AttributeError for QuadrupoleBCTRLVariable
        def side_effect(sim, class_name):
            if class_name == "QuadrupoleBCTRLVariable":
                raise AttributeError(
                    f"Variable class 'QuadrupoleBCTRLVariable' not found in actions module"
                )
            # For other classes, call the real function
            return real_get_cls(sim, class_name)
        
        mock_get_cls.side_effect = side_effect
        
        # Create virtual accelerator; should not raise despite validation failure
        accelerator = factory.create_virtual_accelerator(simulator, "CU_HXR")
        
        # Verify a warning was logged for the failed variable
        assert any(
            "Skipping variable QuadrupoleBCTRLVariable" in record.getMessage()
            and record.name == factory.__name__
            for record in caplog.records
        ), "Expected warning not found in logs"
        
        # Verify the accelerator was still created
        assert accelerator is not None
        # Verify that other variables were still created (e.g., BPM variables)
        assert any(
            isinstance(var, bmad_actions.BPMXVariable)
            for var in accelerator.supported_variables.values()
        ), "Other variables should still be created when one fails"
