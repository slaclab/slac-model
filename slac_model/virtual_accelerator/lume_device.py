"""slac-devices objects backed by an in-process LUME model instead of EPICS.

A slac-devices device (``Magnet``, ``Screen``, ...) reads and writes its
hardware through the ``LazyPV`` objects in its ``controls_information.PVs``.
``create_lume_device`` builds the device from slac-db as usual, then replaces
every PV that a LUME model serves with a ``ModelPV`` that calls the model's
``get``/``set`` directly. Code written against slac-devices (measurements,
optimizers, tests) can then run against a virtual accelerator unchanged,
without a PV server or network access.

PVs that the model does not serve are left as ordinary ``LazyPV`` objects, so
accessing them still opens a real EPICS connection.

Requires the ``devices`` extra: ``pip install "slac-model[devices]"``.

Example
-------
Run a QE04 quad scan onto OTR2 against the Cheetah virtual accelerator::

    from slac_model.models.cu import get_cu_hxr_cheetah_va
    from slac_model.virtual_accelerator.lume_device import create_lume_device

    va = get_cu_hxr_cheetah_va(start_element="QE01", end_element="OTR2")
    magnet = create_lume_device("QE04", va)
    screen = create_lume_device("OTR2", va)

    magnet.bctrl = -0.3  # sets QUAD:IN20:525:BCTRL in the model, which re-tracks the beam
    image = screen.image  # simulated OTR2 image, reshaped and oriented by slac-devices
"""

from slac_tools.lazy_pv import LazyPV

from slac_devices.reader import create_device
import numpy as np

class _OfflinePV(LazyPV):
    """A LazyPV that can never open a real EPICS connection.

    Any ``LazyPV`` method that is not overridden by a subclass (for example
    ``add_callback``) raises instead of connecting to EPICS.
    """

    def _ensure_connected(self):
        """Refuse to connect.

        Raises
        ------
        RuntimeError
            Always, since this PV is not reachable over EPICS.
        """
        raise RuntimeError(f"{self.pvname} is not served by the virtual accelerator")

class ModelPV(_OfflinePV):
    """LazyPV backed by an in-process LUMEModel instead of EPICS.

    Implements the subset of the ``LazyPV`` interface used by slac-devices
    (``get``, ``put``, ``get_ctrlvars``) on top of a LUME model. The variable
    named ``pvname`` must be in ``model.supported_variables``. Callbacks are not
    supported.

    Parameters
    ----------
    pvname : str
        EPICS PV name, which is also the name of the model variable.
    model : LUMEModel
        Model that serves ``pvname``.
    """
    def __init__(self, pvname, model):
        super().__init__(pvname)
        self._model = model

    def get(self, as_numpy=False, as_string=False, timeout=None, **kw):
        """Read the variable's current value from the model.

        Torch tensors are converted to numpy. Arrays are flattened, like an
        EPICS waveform, and 0-d values become Python scalars. ``as_numpy``,
        ``as_string`` and ``timeout`` are accepted for compatibility with
        ``LazyPV.get`` but ignored: enum variables already return their string.

        Parameters
        ----------
        as_numpy : bool, optional
            Ignored.
        as_string : bool, optional
            Ignored.
        timeout : float, optional
            Ignored; model reads do not time out.

        Returns
        -------
        Any
            Flattened ``numpy.ndarray`` for array variables, otherwise a scalar
            or string.
        """
        v = self._model.get([self.pvname])[self.pvname]
        if hasattr(v, "detach"):                 # torch -> numpy
            v = v.detach().cpu().numpy()
        if isinstance(v, np.ndarray) and v.ndim > 0:
            return v.ravel()                     # Screen.image reshapes itself
        if np.ndim(v) == 0:
            return np.asarray(v).item()
        return v

    def put(self, value=None, wait=False, **kw):
        """Write ``value`` to the variable through ``model.set``.

        Enum variables accept either an option string or an integer index into
        ``options``, since slac-devices writes enum PVs by index (for example
        ``Magnet.trim()``). The model applies the write synchronously, so
        ``wait`` is ignored.

        Parameters
        ----------
        value : Any
            New value for the variable.
        wait : bool, optional
            Ignored.

        Returns
        -------
        int
            Always 1, matching a successful ``epics.PV.put``.
        """
        var = self._model.supported_variables[self.pvname]
        if hasattr(var, "options") and isinstance(value, int):
            value = var.options[value]           # enum puts arrive as an index, e.g. Magnet.trim()
        self._model.set({self.pvname: value})
        return 1

    def get_ctrlvars(self, timeout=None, **kw):
        """Return EPICS-style control variables for the variable.

        Only ``enum_strs`` is provided, which slac-devices uses to look up enum
        options such as ``Magnet.ctrl_options``.

        Parameters
        ----------
        timeout : float, optional
            Ignored.

        Returns
        -------
        dict
            ``{"enum_strs": [...]}`` for enum variables, otherwise ``{}``.
        """
        var = self._model.supported_variables[self.pvname]
        return {"enum_strs": list(var.options)} if hasattr(var, "options") else {}


def create_lume_device(name, model):
    """Create a slac-devices device whose served PVs read and write ``model``.

    The device is built with ``slac_devices.reader.create_device``. Each of its
    PVs whose name is in ``model.supported_variables`` is replaced with a
    ``ModelPV``; the rest are left as ``LazyPV`` and still connect to EPICS
    if used.

    Parameters
    ----------
    name : str
        slac-db device name, e.g. ``"QE04"`` or ``"OTR2"``.
    model : LUMEModel
        Model serving the device's PVs, e.g. from
        ``slac_model.models.cu.get_cu_hxr_cheetah_va``.

    Returns
    -------
    Device
        The slac-devices object (``Magnet``, ``Screen``, ...) for ``name``.
    """
    device = create_device(name)
    pvs = device.controls_information.PVs
    swapped = {
        name: ModelPV(pv.pvname, model)
        for name, pv in pvs
        if pv is not None and pv.pvname in model.supported_variables
    }
    # PVSet and ControlInformation are frozen pydantic models, so rebuild the PVSet
    object.__setattr__(device.controls_information, "PVs", pvs.model_copy(update=swapped))
    return device
