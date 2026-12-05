import warnings

import slac_db.device as device


_CAVITY_CS_PREFIXES = {"KLYS", "ACCL", "LCAV"}

_BEAM_PATH_BEAMCODE = {
    "CU_HXR": 1,
    "CU_SXR": 2,
}

_MAGNET_DES_ATTRS = {
    "BEND": ["BDES"],
    "BTRM": ["BDES"],
    "QUAD": ["BDES"],
    "SOLE": ["BDES"],
    "XCOR": ["BDES"],
    "YCOR": ["BDES"],
}

_BPM_MEAS_ACCESSORS = ("x", "y", "tmit")

_PROF_MEAS_ACCESSORS = (
    "image",
    "n_bits",
    "n_col",
    "n_row",
    "orient_x",
    "orient_y",
    "resolution",
)


def _extract_address(built_device, accessor):
    a = built_device.accessor.get(accessor, {})
    if a:
        return a.cs_address
    return None


def _klys_pvs(built_device, beamcode):
    """Return (amplitude_pv, phase_pv, beamcode_pv) for a cavity device.

    Looks up the beamcode-specific DES accessors on the device,
    falling back to the plain amplitude/phase_desired entries if the
    beamcode-specific keys are absent. The beamcode PV comes from the
    'beamcode{N}' accessor entry. Any return slot may be None.

    Args:
        built_device: A device object returned by
            `slac_db.device.build_device(...)`, with an `.accessor`
            mapping of accessor_name -> row with `.cs_address`.
        beamcode (int): Klystron beamcode (e.g. 1 for CU_HXR).

    Returns:
        tuple[str | None, str | None, str | None]:
            (amplitude_pv, phase_pv, beamcode_pv)
    """
    ampl_pv = (
        _extract_address(built_device, f"amplitude_des_beamcode{beamcode}")
        or _extract_address(built_device, "amplitude_des")
        or _extract_address(built_device, "amplitude")
    )
    phase_pv = (
        _extract_address(built_device, f"phase_desired_beamcode{beamcode}")
        or _extract_address(built_device, "phase_desired")
    )
    beamcode_pv = _extract_address(built_device, f"beamcode{beamcode}")
    return ampl_pv, phase_pv, beamcode_pv


def get_model_pvs(devices, beampath=None):
    """Return a flat list of PVs for a list of MAD devices. The list
    can then be used to instantiate a LIVE model.

    Cavity-shaped entries (cs_name prefix in KLYS/ACCL/LCAV) contribute
    their resolved amplitude, phase, and beamcode DES PVs when present.
    Magnet entries contribute cs_name:BDES per device_type. BPM
    entries contribute their x, y, and tmit measurement PVs when
    present. PROF entries contribute their image, n_bits, n_col,
    n_row, orient_x, orient_y, and resolution PVs when present.

    Fetches every device's row + accessors in a single
    `slac_db.device.build_device(...)` call, then resolves PVs in
    memory.

    Args:
        devices (list[str]): MAD device names (e.g. the return of
            `get_devices(beampath=..., device_type=...)`).
        beampath (str) optional: Beam path name used to resolve the
            klystron beamcode (CU_HXR -> 1, CU_SXR -> 2). Without it,
            cavity-shaped devices are skipped with a warning.

    Returns:
        list[str]: PV names in input order; cavity entries contribute
            up to three PVs (amplitude, phase, beamcode); magnet
            entries contribute one (BDES); BPM entries contribute up
            to three PVs (x, y, tmit); PROF entries contribute up to
            seven PVs (image, n_bits, n_col, n_row, orient_x,
            orient_y, resolution).

    Warns:
        UserWarning: For each skipped device: a cavity-shaped device
            without a beampath beamcode mapping, or a device whose
            `device_type` is not supported (cavity-shaped, in
            `_MAGNET_DES_ATTRS`, BPM, or PROF). Skipped devices
            contribute no PVs.
    """
    beamcode = (
        _BEAM_PATH_BEAMCODE.get(beampath.upper()) if beampath else None
    )
    devices = list(devices)
    built = device.build_device(devices)
    pvs = []
    for mad_name in devices:
        d = built[mad_name]
        cs_name = d.cs_name
        device_type = d.device_type
        cs_prefix = cs_name.split(":")[0] if cs_name else ""
        if cs_prefix in _CAVITY_CS_PREFIXES:
            if beamcode is None:
                warnings.warn(
                    f"Skipping cavity-shaped device {mad_name!r}: beampath "
                    f"{beampath!r} is required for beamcode resolution. "
                    f"Supported: {list(_BEAM_PATH_BEAMCODE)}.",
                    stacklevel=2,
                )
                continue
            for pv in _klys_pvs(d, beamcode):
                if pv:
                    pvs.append(pv)
        elif device_type in _MAGNET_DES_ATTRS:
            for suffix in _MAGNET_DES_ATTRS[device_type]:
                pvs.append(f"{cs_name}:{suffix}")
        elif device_type == "BPM":
            for accessor in _BPM_MEAS_ACCESSORS:
                pv = _extract_address(d, accessor)
                if pv:
                    pvs.append(pv)
        elif device_type == "PROF":
            for accessor in _PROF_MEAS_ACCESSORS:
                pv = _extract_address(d, accessor)
                if pv:
                    pvs.append(pv)
        else:
            warnings.warn(
                f"Skipping device {mad_name!r}: unsupported device type "
                f"{device_type!r} (cs_name={cs_name!r}). Supported: "
                f"{', '.join(sorted(list(_MAGNET_DES_ATTRS) + ['BPM', 'PROF']))}.",
                stacklevel=2,
            )
    return pvs
