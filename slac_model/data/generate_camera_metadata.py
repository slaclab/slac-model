"""Generate profile monitor YAML using pluggable lookup strategies.

Each output field (n_row, n_col, resolution, orient_x, orient_y) is resolved by trying an ordered
list of strategies until one returns a usable value. Each device is first
checked against a list of skip rules. To change behavior, edit
``FIELD_STRATEGIES`` or ``SKIP_RULES`` below; the generation loop stays the same.

n_row, n_col and resolution are required: a camera missing any of them is left
out of the output. orient_x and orient_y are optional: if they can't be read,
the camera is still written with those fields set to ``None`` (``null`` in YAML).

Requires channel access (run on a machine with EPICS CA connectivity).

Usage:
    python generate_camera_metadata.py [--output camera_metadata.yaml]

By default the output is written to ``camera_metadata.yaml`` next to this script.
"""
import argparse
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone

import yaml
from epics import caget

from slac_db.device import get_devices, get_all_accessors, get_attribute
from slac_tools.epics_data import get_archived

DEFAULT_OUTPUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_metadata.yaml")

# Cameras that are no longer in service; skipped regardless of PV state.
INACTIVE_CAMERAS = [
    "YAGS:IN20:211",
    "OTRS:IN20:541",
    "OTRS:LI21:237",
    "OTRS:LI21:291",
]


@dataclass
class Camera:
    """Everything a strategy or skip rule may need to know about a device."""

    device: str
    cs_name: str
    accessors: dict = field(default_factory=dict)


# --- PV locators: decide *which* PV to read --------------------------------


class PVLocator(ABC):
    @abstractmethod
    def locate(self, camera):
        """Return the PV name for this camera, or ``None`` if unavailable."""


class TemplatePV(PVLocator):
    """PV built from a format string, e.g. ``"{cs_name}:ArraySizeX_RBV"``."""

    def __init__(self, template):
        self.template = template

    def locate(self, camera):
        return self.template.format(cs_name=camera.cs_name, device=camera.device)

    def __repr__(self):
        return f"TemplatePV({self.template!r})"


class AccessorPV(PVLocator):
    """PV taken from the device database accessors, e.g. ``"n_row"``."""

    def __init__(self, accessor):
        self.accessor = accessor

    def locate(self, camera):
        return camera.accessors.get(self.accessor)

    def __repr__(self):
        return f"AccessorPV({self.accessor!r})"


# --- Value strategies: decide *how* to read it -------------------------------


class ValueStrategy(ABC):
    def __init__(self, locator):
        self.locator = locator

    def fetch(self, camera):
        """Return ``(pv, value)``; ``value`` is ``None`` on failure."""
        pv = self.locator.locate(camera)
        if pv is None:
            return None, None
        return pv, self.read(pv)

    @abstractmethod
    def read(self, pv):
        """Read a single PV, returning ``None`` on failure."""

    def __repr__(self):
        return f"{type(self).__name__}({self.locator!r})"


class Caget(ValueStrategy):
    """Read the live value over channel access.

    Set ``as_string=True`` for enum PVs to get the state name, e.g. ``"Negative"``.
    """

    def __init__(self, locator, as_string=False):
        super().__init__(locator)
        self.as_string = as_string

    def read(self, pv):
        return caget(pv, as_string=self.as_string)


class Archiver(ValueStrategy):
    """Read the most recent value from the LCLS archiver."""

    def read(self, pv):
        try:
            return get_archived([pv], datetime.now(timezone.utc), allow_missing=True).get(pv)
        except Exception as e:
            print(f"Archiver lookup failed for {pv}: {e}")
            return None


# --- Field resolution --------------------------------------------------------


def nonzero(value):
    return value is not None and value != 0


def not_none(value):
    return value is not None


@dataclass
class FieldSpec:
    """Ordered strategies for one field and the test for a usable value.

    If ``required`` is False, a camera is still written when the field can't
    be read; the field is left as ``None``.
    """

    strategies: list
    is_valid: callable = not_none
    required: bool = True

    def resolve(self, camera):
        """Return the first valid value.

        If no strategy gives a valid value, return the first non-None value
        read (e.g. a 0 size), or ``None`` if every read failed.
        """
        fallback = None
        for strategy in self.strategies:
            pv, value = strategy.fetch(camera)
            if pv is None:
                continue
            if self.is_valid(value):
                return value
            print(f"{camera.device}: {strategy!r} gave {value!r} from {pv}, trying next...")
            if fallback is None:
                fallback = value
        return fallback


FIELD_STRATEGIES = {
    "n_row": FieldSpec(
        [
            Caget(TemplatePV("{cs_name}:ArraySizeX_RBV")),
            Caget(AccessorPV("n_row")),
            Archiver(TemplatePV("{cs_name}:ArraySizeX_RBV")),
            Archiver(AccessorPV("n_row")),
        ],
        is_valid=nonzero,
    ),
    "n_col": FieldSpec(
        [
            Caget(TemplatePV("{cs_name}:ArraySizeY_RBV")),
            Caget(AccessorPV("n_col")),
            Archiver(TemplatePV("{cs_name}:ArraySizeY_RBV")),
            Archiver(AccessorPV("n_col")),
        ],
        is_valid=nonzero,
    ),
    "resolution": FieldSpec(
        [
            Caget(AccessorPV("resolution")),
            Archiver(AccessorPV("resolution")),
        ],
    ),
    # Enum PVs ("Positive"/"Negative"); the archiver only stores the enum index.
    "orient_x": FieldSpec(
        [Caget(AccessorPV("orient_x"), as_string=True)],
        required=False,
    ),
    "orient_y": FieldSpec(
        [Caget(AccessorPV("orient_y"), as_string=True)],
        required=False,
    ),
}


# --- Skip rules: return a reason string to skip, or None to keep -------------


def skip_inactive(camera):
    if camera.cs_name in INACTIVE_CAMERAS:
        return f"inactive camera ({camera.cs_name})"


def skip_missing_accessor(name):
    def rule(camera):
        if not camera.accessors.get(name):
            return f"missing {name} accessor PV"

    return rule


SKIP_RULES = [
    skip_inactive,
    skip_missing_accessor("resolution"),
]


# --- Generation --------------------------------------------------------------


def build_camera_entry(camera, field_strategies=FIELD_STRATEGIES):
    """Resolve all fields for a camera.

    Return ``None`` (camera skipped) if a required field is missing. Optional
    fields that can't be read are written as ``None``.
    """
    values = {name: spec.resolve(camera) for name, spec in field_strategies.items()}
    missing = [
        name for name, value in values.items()
        if value is None and field_strategies[name].required
    ]
    if missing:
        print(f"Skipping {camera.device}: no strategy returned a value for {missing}")
        return None
    return {
        "name": camera.cs_name,
        "n_row": int(values["n_row"]),
        "n_col": int(values["n_col"]),
        "resolution": float(values["resolution"]),
        "orient_x": values["orient_x"],
        "orient_y": values["orient_y"],
    }


def generate_camera_info(
    output_path=DEFAULT_OUTPUT,
    field_strategies=FIELD_STRATEGIES,
    skip_rules=SKIP_RULES,
):
    cameras = {}
    for device in get_devices(device_type="PROF"):
        camera = Camera(
            device=device,
            cs_name=get_attribute(device, "cs_name"),
            accessors=get_all_accessors(device),
        )
        reason = next((r for r in (rule(camera) for rule in skip_rules) if r), None)
        if reason:
            print(f"Skipping {device}: {reason}")
            continue
        entry = build_camera_entry(camera, field_strategies)
        if entry is not None:
            cameras[device] = entry
    with open(output_path, "w") as f:
        yaml.dump(cameras, f, default_flow_style=False, sort_keys=False)
    print(f"Wrote {len(cameras)} cameras to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate profile monitor YAML")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output YAML path")
    args = parser.parse_args()
    generate_camera_info(args.output)
