from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from epics import caget
from pykern.pkcollections import PKDict

import slac_db.device
from slac_tools.epics_data import get_archived


OUTPUT = Path(__file__).parent / "camera_metadata.yaml"

INACTIVE_CAMERAS: list[str] = [
    "YAGS:IN20:211",
    "OTRS:IN20:541",
    "OTRS:LI21:237",
    "OTRS:LI21:291",
]

def get_archived_wrapper(pv: str) -> Any:
    try:
        return get_archived(
            [pv],
            datetime.now(timezone.utc),
            allow_missing=True
        ).get(pv)
    except Exception as e:
        print(f"Archiver lookup failed for {pv}: {e}")
        return None


def caget_string(pv: str) -> str | None:
    """ caget for enum PVs, e.g. "Positive"/"Negative". """
    return caget(pv, as_string=True)

# def pvget_string(pv)
# placeholder for pvget method

#def lume_model_get_string(pv)
# placeholder for grabbing value from a lume_model (off chance of other sources in consideration)

def get_pv(device: PKDict, field: str) -> str | None:
    """ PV for a field: non_accessors template first, then the slac_db accessor. """
    if field in non_accessors:
        return f"{device.cs_name}:{non_accessors[field]}"
    # slac_db accessor rows: {accessor_name, py_type, cs_address, ...}
    if (meta := device.accessor.get(field)) is not None:
        return meta.cs_address
    return None


def apply_first_method(
    candidates: list[Callable[[str], Any]], device: PKDict, accessor: str
) -> dict[str, Any]:
    """ Return the first value that we get from a candidate. """
    pv = get_pv(device, accessor)
    if pv is None:
        return {accessor: None}
    for c in candidates:
        if (out := c(pv)) is not None:
            return {accessor: out.item() if hasattr(out, "item") else out}
    return {accessor: None}


def is_valid_device(device: PKDict) -> bool:
    """ Apply filters """
    return (
        device.cs_name not in INACTIVE_CAMERAS
        and device.accessor.get("resolution") is not None
    )


archive_accessors: list[str] = ["resolution"] #["n_row", "n_col", "resolution"] temp commented out
live_accessors: list[str] = ["orient_x", "orient_y"]

# Fields read from f"{cs_name}:{suffix}" instead of a slac_db accessor.
non_accessors: dict[str, str] = {"n_row": "ArraySizeX_RBV", "n_col": "ArraySizeY_RBV"}
required: list[str] = [*non_accessors, *archive_accessors]

def build_entry(device: PKDict) -> dict[str, Any] | None:
    """ Read one device; return None if a required (archived) value is missing. """
    methods: list[Callable[[str], Any]] = [caget, get_archived_wrapper] # Store methods in a list
    entry: dict[str, Any] = {"name": device.cs_name}
    for a in required:
        entry.update(apply_first_method(methods, device, a))

    # Second filter: drop devices whose required values couldn't be read,
    # before spending any live reads on them.
    missing = [a for a in required if entry[a] is None]
    if missing:
        print(f"Skipping {device.device_name}: missing {missing}")
        return None
    for a in live_accessors:
        entry.update(apply_first_method([caget_string], device, a))
    return entry


def build_entries() -> dict[str, dict[str, Any]]:
    devices = [
        d for d in slac_db.device.build_device(device_type = "PROF").values()
        if is_valid_device(d)
    ]
    out: dict[str, dict[str, Any]] = {}
    for d in devices:
        if (entry := build_entry(d)) is not None:
            out[d.device_name] = entry
    return out


if __name__ == "__main__":
    entries = build_entries()
    with open(OUTPUT, "w") as f:
        yaml.dump(entries, f, default_flow_style=False, sort_keys=False)
    print(f"Wrote {len(entries)} cameras to {OUTPUT}")
