"""Utilities for managing backend-specific variable classes and models.

This module provides functions to select the appropriate variable classes and
model classes based on the simulator type. Variable classes are created on-demand
for each backend using the generic definitions from the appropriate actions module:
- bmad_actions.py for Bmad/Tao
- torch_actions.py for torch-based backends (Cheetah)

Conversion module paths are declared per backend class and resolved on first use.
"""

from typing import Any, Type
from lume.model import LUMEModel
from lume.variables import Variable

from slac_model.virtual_accelerator import ACCESSOR_MAPPING, CHEETAH_ACCESSOR_MAPPING


def get_backend_config(simulator: Any) -> dict[str, Any]:
    """Get backend configuration based on simulator type.
    
    This function identifies the simulator backend and returns the appropriate
    model class, device name getter function, conversion module, and actions module.
    
    Args:
        simulator: The simulator instance (e.g., Tao, CheetahSimulator).
        
    Returns:
        Dictionary containing:
            - 'model_class': LUME model class to use
            - 'get_device_names': Function to get device names from simulator
            - 'conversion_module': The conversion module for get/set functions
            - 'actions_module': The actions module with variable class definitions
            - 'backend_name': String identifier for the backend
            - 'accessor_mapping': Device type -> accessor -> variable class name
            
    Raises:
        ValueError: If the simulator type is not supported.
    """
    # Try Bmad/Tao backend first (lazy import to make it optional)
    try:
        from pytao import Tao
        if isinstance(simulator, Tao):
            from lume_bmad.model import LUMEBmadModel
            from slac_model.model_tools.bmad import get_bmad_device_names
            from slac_model.pv_conversion import bmad
            from slac_model.virtual_accelerator import bmad_actions
            
            return {
                'model_class': LUMEBmadModel,
                'get_device_names': get_bmad_device_names,
                'conversion_module': bmad,
                'actions_module': bmad_actions,
                'backend_name': 'bmad',
                'accessor_mapping': ACCESSOR_MAPPING,
            }
    except ImportError:
        pass
    
    # Try Cheetah backend (lazy import to make it optional)
    try:
        from lume_cheetah.simulator import CheetahSimulator
        if isinstance(simulator, CheetahSimulator):
            from lume_cheetah.model import LUMECheetahModel
            from slac_model.model_tools.cheetah import get_cheetah_device_names
            from slac_model.pv_conversion import cheetah
            from slac_model.virtual_accelerator import torch_actions
            
            return {
                'model_class': LUMECheetahModel,
                'get_device_names': get_cheetah_device_names,
                'conversion_module': cheetah,
                'actions_module': torch_actions,
                'backend_name': 'cheetah',
                'accessor_mapping': CHEETAH_ACCESSOR_MAPPING,
            }
    except ImportError:
        pass
    
    raise ValueError(
        f"Unsupported simulator type: {type(simulator).__name__}. "
        "This could mean neither Bmad nor Cheetah backends are available, "
        "or the simulator is not an instance of a known backend."
    )



def get_variable_class(
    simulator: Any,
    variable_class_name: str,
) -> Type[Variable]:
    """Get the variable class for the given simulator backend.
    
    Returns the static variable class from the appropriate actions module.
    The class resolves its declared conversion module on first use,
    ensuring the correct backend is used for get/set operations.
    
    The variable class is imported from the appropriate actions module:
    - bmad_actions.py for Bmad/Tao
    - torch_actions.py for torch-based backends (Cheetah)

    Args:
        simulator: The simulator instance.
        variable_class_name: Name of the variable class to retrieve.
        
    Returns:
        The static variable class with built-in backend binding.
        
    Raises:
        ValueError: If simulator type is unsupported.
        AttributeError: If variable class doesn't exist in the appropriate actions module
                       or required backend functions are missing.
    """
    backend_config = get_backend_config(simulator)
    actions_module = backend_config['actions_module']
    conversion_module = backend_config['conversion_module']
    
    if not hasattr(actions_module, variable_class_name):
        raise AttributeError(
            f"Variable class '{variable_class_name}' not found in "
            f"slac_model.virtual_accelerator.{actions_module.__name__.split('.')[-1]}"
        )
    
    variable_class = getattr(actions_module, variable_class_name)
    
    # Validate that backend functions exist
    _validate_backend_functions(variable_class, conversion_module, variable_class_name)
    
    return variable_class


def get_accessor_mapping(simulator: Any) -> dict[str, dict[str, str]]:
    """Get the device type -> accessor -> variable class mapping for the backend.

    Args:
        simulator: The simulator instance.

    Returns:
        The accessor mapping supported by this simulator's backend.

    Raises:
        ValueError: If simulator type is unsupported.
    """
    return get_backend_config(simulator)['accessor_mapping']


def get_model_class(simulator: Any) -> Type[LUMEModel]:
    """Get the LUME model class for the given simulator backend.
    
    Args:
        simulator: The simulator instance.
        
    Returns:
        The LUME model class to use for this simulator.
        
    Raises:
        ValueError: If simulator type is unsupported.
    """
    backend_config = get_backend_config(simulator)
    return backend_config['model_class']


def _validate_backend_functions(
    variable_class: Type[Variable],
    conversion_module: Any,
    variable_class_name: str,
) -> None:
    """Validate that required backend functions exist in the conversion module.
    
    Args:
        variable_class: The variable class to check.
        conversion_module: The backend conversion module.
        variable_class_name: Name of the variable class (for error messages).
        
    Raises:
        AttributeError: If required functions don't exist in the conversion module.
    """
    # Check for get_function in model_fields
    if hasattr(variable_class, 'model_fields'):
        get_field = variable_class.model_fields.get('get_function')
        if get_field and get_field.default:
            get_func_name = get_field.default
            if not hasattr(conversion_module, get_func_name):
                raise AttributeError(
                    f"Backend function '{get_func_name}' required by {variable_class_name} "
                    f"not found in conversion module {conversion_module.__name__}"
                )
        
        # Check for set_function in model_fields
        set_field = variable_class.model_fields.get('set_function')
        if set_field and set_field.default:
            set_func_name = set_field.default
            if not hasattr(conversion_module, set_func_name):
                raise AttributeError(
                    f"Backend function '{set_func_name}' required by {variable_class_name} "
                    f"not found in conversion module {conversion_module.__name__}"
                )


def get_simulator_device_names(simulator: Any) -> list[str]:
    """Get all device names from the simulator.
    
    Args:
        simulator: The simulator instance.
        
    Returns:
        List of device names in the simulator.
        
    Raises:
        ValueError: If simulator type is unsupported.
    """
    backend_config = get_backend_config(simulator)
    device_name_getter = backend_config['get_device_names']
    return device_name_getter(simulator)
