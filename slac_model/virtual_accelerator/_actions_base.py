"""Shared base classes, mixins, and device definitions for action variables.

This module contains:

1. AgnosticSimulatorMixin - Resolves class-declared backend conversion modules
2. _ReadbackFromControlMixin - Common readback behavior for readback variables
3. Device-specific base classes (mixins) - Define get/set functions, units, and other
   attributes for each device type. These are meant to be combined with a backend-
   specific ScalarVariable base class (from lume or lume_torch).

Usage pattern:
    # In a backend-specific module (bmad_actions.py or torch_actions.py):
    
    class ScalarVariable(AgnosticSimulatorMixin, LumeScalarVariable):
        _conversion_module_path = "slac_model.pv_conversion.bmad"
    
    class QuadrupoleBCTRLVariable(ScalarVariable, _QuadrupoleBCTRLVariableMixin):
        pass
"""

from typing import Any, ClassVar
from abc import ABC
from functools import cache
from importlib import import_module
from types import ModuleType

from lume.actions import ReadOnlyActionMixin, WritableActionMixin


@cache
def _resolve_conversion_module(path: str) -> ModuleType:
    return import_module(path)


class AgnosticSimulatorMixin(ABC):
    """Resolve the backend declared by each variable class on first use.

    The shared cache holds module objects outside instance state, so variables
    can use ordinary deepcopy and serialization without copying Python modules.
    Backend classes must declare _conversion_module_path. Missing optional
    dependencies are reported when the conversion module is first requested.
    """
    element_name: str
    _conversion_module_path: ClassVar[str | None] = None

    def get_conversion_module(self) -> ModuleType:
        """Return the shared backend module without storing it on this instance."""
        if self._conversion_module_path is None:
            raise RuntimeError(
                f"Conversion module path not set for {type(self).__name__}."
            )
        try:
            return _resolve_conversion_module(self._conversion_module_path)
        except ImportError as error:
            raise RuntimeError(
                f"Cannot load conversion module {self._conversion_module_path!r} "
                f"for {type(self).__name__}. Error: {error}"
            ) from error

    def _get(self, simulator: Any) -> Any:
        get_func_name = getattr(self, 'get_function', None)
        if get_func_name is None:
            raise NotImplementedError(
                f"{type(self).__name__} must implement _get() or define get_function"
            )
        module = self.get_conversion_module()
        return getattr(module, get_func_name)(simulator, self.element_name)

    def _set(self, simulator: Any, value: Any) -> None:
        set_func_name = getattr(self, 'set_function', None)
        if set_func_name is None:
            raise NotImplementedError(
                f"{type(self).__name__} must implement _set() or define set_function"
            )
        module = self.get_conversion_module()
        return getattr(module, set_func_name)(simulator, self.element_name, value)


class _ReadbackFromControlMixin(ReadOnlyActionMixin):
    """Common readback behavior for variables that share control get logic.
    
    This mixin is used for variables that represent the actual/readback value
    of a control property (e.g., BACT vs BCTRL). It marks the variable as
    read-only and provides the standard readback behavior.
    """

    read_only: bool = True

    def _get(self, simulator: Any) -> Any:
        # Skip ReadOnlyActionMixin's abstract _get and delegate to the next class.
        return super(ReadOnlyActionMixin, self)._get(simulator)

    def _set(self, simulator: Any, value: Any) -> None:
        raise RuntimeError(f"{self.name} is read-only")


# ============================================================================
# Device-Specific Base Classes (Mixins)
# ============================================================================
# Each device class below defines the attributes and behavior for a specific
# device type. They are intended to be combined with a backend-specific
# ScalarVariable or EnumVariable base class using multiple inheritance.
#
# Example:
#     class QuadrupoleBCTRLVariable(ScalarVariable, _QuadrupoleBCTRLVariableMixin):
#         pass


class _QuadrupoleBCTRLVariableMixin(WritableActionMixin):
    """Mixin for quadrupole strength control variables."""
    unit: str = "kG-m"
    get_function: str = "get_quadrupole_bctrl"
    set_function: str = "set_quadrupole_bctrl"


class _QuadrupoleBACTVariableMixin(_ReadbackFromControlMixin):
    """Mixin for quadrupole strength readback variables."""
    pass

class _QuadrupoleCTRLVariableMixin(WritableActionMixin):
    """Mixin for quadrupole control variables."""
    get_function: str = "get_quadrupole_ctrl"
    set_function: str = "set_quadrupole_ctrl"
    options: list[str] = [
    "Ready", "TRIM", "PERTURB", "BCON_TO_BDES", "SAVE_BDES", 
    "LOAD_BDES","UNDO_BDES", "DAC_ZERO", "CALIB", "STDZ", "RESET",
    ]
    default_value: str = "Ready"

class _SolenoidBCTRLVariableMixin(WritableActionMixin):
    """Mixin for solenoid strength control variables."""
    unit: str = "kG"
    get_function: str = "get_solenoid_bctrl"
    set_function: str = "set_solenoid_bctrl"


class _SolenoidBACTVariableMixin(_ReadbackFromControlMixin):
    """Mixin for solenoid strength readback variables."""
    pass


class _CavityAMPLVariableMixin(WritableActionMixin):
    """Mixin for cavity amplitude control variables."""
    unit: str = "MV"
    get_function: str = "get_cavity_ampl"
    set_function: str = "set_cavity_ampl"


class _CavityPHASVariableMixin(WritableActionMixin):
    """Mixin for cavity phase control variables."""
    unit: str = "degrees"
    get_function: str = "get_cavity_phas"
    set_function: str = "set_cavity_phas"


class _HKickerBCTRLVariableMixin(WritableActionMixin):
    """Mixin for horizontal kicker strength control variables."""
    unit: str = "kG-m"
    get_function: str = "get_hkicker_bctrl"
    set_function: str = "set_hkicker_bctrl"


class _HKickerBACTVariableMixin(_ReadbackFromControlMixin):
    """Mixin for horizontal kicker strength readback variables."""
    pass


class _VKickerBCTRLVariableMixin(WritableActionMixin):
    """Mixin for vertical kicker strength control variables."""
    unit: str = "kG-m"
    get_function: str = "get_vkicker_bctrl"
    set_function: str = "set_vkicker_bctrl"


class _VKickerBACTVariableMixin(_ReadbackFromControlMixin):
    """Mixin for vertical kicker strength readback variables."""
    pass


class _BminVariableMixin(_ReadbackFromControlMixin):
    """Mixin for minimum field strength variables."""
    unit: str = ""
    get_function: str = "get_bmin"


class _BmaxVariableMixin(_ReadbackFromControlMixin):
    """Mixin for maximum field strength variables."""
    unit: str = ""
    get_function: str = "get_bmax"


class _ControlStateVariableMixin(_ReadbackFromControlMixin):
    """Mixin for control state enum variables."""
    options: list[str] = ["Local", "Remote", "Off"]
    default_value: str = "Off"
    get_function: str = "get_control_state"


class _BPMXVariableMixin(_ReadbackFromControlMixin):
    """Mixin for BPM X position variables."""
    unit: str = "mm"
    get_function: str = "get_bpm_x"


class _BPMYVariableMixin(_ReadbackFromControlMixin):
    """Mixin for BPM Y position variables."""
    unit: str = "mm"
    get_function: str = "get_bpm_y"


class _BPMTMITDummyVariableMixin(_ReadbackFromControlMixin):
    """Mixin for BPM TMIT (total intensity) variables."""
    unit: str = ""
    get_function: str = "get_bpm_tmit"


class _KlystronENLDVariableMixin(WritableActionMixin):
    """Mixin for klystron ENLD (energy load) control variables."""
    unit: str = "MeV"
    get_function: str = "get_klystron_enld"
    set_function: str = "set_klystron_enld"


class _KlystronPDESVariableMixin(WritableActionMixin):
    """Mixin for klystron PDES (phase desired) control variables."""
    unit: str = "degrees"
    get_function: str = "get_klystron_pdes"
    set_function: str = "set_klystron_pdes"


class _KlystronPACTVariableMixin(_ReadbackFromControlMixin):
    """Mixin for klystron PACT (phase actual) readback variables."""
    pass


class _KlystronBeamcode1StatVariableMixin(WritableActionMixin):
    """Mixin for klystron BEAMCODE1 status: PV == 1 -> on (IN_USE=1)."""
    unit: str = "bit"
    get_function: str = "get_klystron_beamcode1_stat"
    set_function: str = "set_klystron_beamcode1_stat"


class _KlystronBeamcode2StatVariableMixin(WritableActionMixin):
    """Mixin for klystron BEAMCODE2 status: PV == 1 -> on (IN_USE=1)."""
    unit: str = "bit"
    get_function: str = "get_klystron_beamcode2_stat"
    set_function: str = "set_klystron_beamcode2_stat"


class _CavityAREQVariableMixin(WritableActionMixin):
    """Mixin for cavity AREQ (amplitude request) control variables."""
    unit: str = "MV"
    get_function: str = "get_cavity_areq"
    set_function: str = "set_cavity_areq"


class _CavityAREQReadbackVariableMixin(_ReadbackFromControlMixin):
    """Mixin for cavity AREQ (amplitude request) readback variables."""
    pass


class _CavityPREQVariableMixin(WritableActionMixin):
    """Mixin for cavity PREQ (phase request) control variables."""
    unit: str = "degrees"
    get_function: str = "get_cavity_preq"
    set_function: str = "set_cavity_preq"


class _CavityPREQReadbackVariableMixin(_ReadbackFromControlMixin):
    """Mixin for cavity PREQ (phase request) readback variables."""
    pass


class _DummyEnumVariableMixin(WritableActionMixin):
    """Mixin for dummy test enum variables."""
    options: list[str] = ["0", "1"]
    default_value: str = "0"
    _value: str = "0"

    def _get(self, simulator: Any) -> Any:
        return self._value

    def _set(self, simulator: Any, value: Any) -> None:
        self._value = value


class _CavityMODECFGVariableMixin(WritableActionMixin):
    """Mixin for cavity mode configuration enum variables."""
    options: list[str] = ["Disable", "ACCEL", "STDBY", "ACCEL_STDBY"]
    default_value: str = "ACCEL_STDBY"
    get_function: str = "get_cavity_modecfg"
    set_function: str = "set_cavity_modecfg"


class _ScreenImageVariableMixin(ReadOnlyActionMixin):
    """Mixin for screen image readback variables."""
    # no more concept of attributes, just functions
    get_function: str = "get_screen_image"


class _ScreenResolutionVariableMixin(ReadOnlyActionMixin):
    """Mixin for screen resolution readback variables."""
    get_function: str = "get_screen_resolution"


class _ScreenImageArrayRowSizeVariableMixin(ReadOnlyActionMixin):
    """Mixin for screen image array size."""
    get_function: str = "get_screen_image_array_row_size"
    unit: str = "pixels"

class _ScreenImageArrayColSizeVariableMixin(ReadOnlyActionMixin):
    """Mixin for screen image array size."""
    get_function: str = "get_screen_image_array_col_size"
    unit: str = "pixels"

class _ScreenOrientationXVariableMixin(WritableActionMixin):
    """Mixin for screen x orientation (X_ORIENT)."""
    get_function: str = "get_screen_orientation_x"
    set_function: str = "set_screen_orientation_x"
    options: list[str] = ["Positive", "Negative"]
    default_value: str = "Positive"

class _ScreenOrientationYVariableMixin(WritableActionMixin):
    """Mixin for screen y orientation (Y_ORIENT)."""
    get_function: str = "get_screen_orientation_y"
    set_function: str = "set_screen_orientation_y"
    options: list[str] = ["Positive", "Negative"]
    default_value: str = "Positive"
