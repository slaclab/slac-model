# Mapping of device types and accessors to LUME variables
ACCESSOR_MAPPING = {
    "QUAD": {
        "bact": "QuadrupoleBACTVariable",
        "bctrl": "QuadrupoleBCTRLVariable",
        "bdes": "QuadrupoleBCTRLVariable",
        "bcon": "QuadrupoleBCTRLVariable",
        "bmax": "BmaxVariable",
        "bmin": "BminVariable",
        "ctrl": "ControlStateVariable"
    },
    "BPM": {
        "tmit": "BPMTMITDummyVariable",
        "x": "BPMXVariable",
        "y": "BPMYVariable"
    },
    "SOLE": {
        "bact": "SolenoidBACTVariable",
        "bctrl": "SolenoidBCTRLVariable",
        "bdes": "SolenoidBCTRLVariable",
        "bcon": "SolenoidBCTRLVariable",
        "bmax": "BmaxVariable",
        "bmin": "BminVariable",
        "ctrl": "ControlStateVariable"
    },
    "XCOR": {
        "bact": "HKickerBACTVariable",
        "bctrl": "HKickerBCTRLVariable",
        "bdes": "HKickerBCTRLVariable",
        "bcon": "HKickerBCTRLVariable",
        "bmax": "BmaxVariable",
        "bmin": "BminVariable",
        "ctrl": "ControlStateVariable"
    },
    "YCOR": {
        "bact": "VKickerBACTVariable",
        "bctrl": "VKickerBCTRLVariable",
        "bdes": "VKickerBCTRLVariable",
        "bcon": "VKickerBCTRLVariable",
        "bmax": "BmaxVariable",
        "bmin": "BminVariable",
        "ctrl": "ControlStateVariable"
    },
    "TCAV": {
        "amplitude_act_beamcode1": "CavityAREQReadbackVariable",
        "amplitude_act_beamcode2": "CavityAREQReadbackVariable",
        "amplitude_des_beamcode1": "CavityAREQVariable",
        "amplitude_des_beamcode2": "CavityAREQVariable",
        "amplitude_fbenb": "DummyEnumVariable",
        "amplitude_fbst": "DummyEnumVariable",
        "amplitude_wocho": "CavityAREQVariable",
        "phase_act_beamcode1": "CavityPREQReadbackVariable",
        "phase_act_beamcode2": "CavityPREQReadbackVariable",
        "phase_des_beamcode1": "CavityPREQVariable",
        "phase_des_beamcode2": "CavityPREQVariable",
        "phase_fbenb": "DummyEnumVariable",
        "phase_fbst": "DummyEnumVariable",
        "rf_enable_beamcode1": "CavityMODECFGVariable",
        "rf_enable_beamcode2": "CavityMODECFGVariable"
    },
    "LCAV": {
        "amplitude": "KlystronENLDVariable",
        "beamcode1": "KlystronBeamcode1StatVariable",
        "beamcode2": "KlystronBeamcode2StatVariable",
        "phase": "KlystronPACTVariable",
        "phase_desired": "KlystronPDESVariable",
        "phase_desired_beamcode1": "KlystronPDESVariable",
        "phase_desired_beamcode2": "KlystronPDESVariable",
    }
}

# Cheetah extends the shared mapping with screens and a CTRL enum that accepts
# magnet commands (e.g. TRIM). These are not implemented for Bmad yet.
CHEETAH_ACCESSOR_MAPPING = {
    **ACCESSOR_MAPPING,
    "QUAD": {**ACCESSOR_MAPPING["QUAD"], "ctrl": "QuadrupoleCTRLVariable"},
    "PROF": {
        "image": "ScreenImageVariable",
        "resolution": "ScreenResolutionVariable",
        "n_row": "ScreenImageArrayRowSizeVariable",
        "n_col": "ScreenImageArrayColSizeVariable",
        "orient_x": "ScreenOrientationXVariable",
        "orient_y": "ScreenOrientationYVariable",
    },
}
