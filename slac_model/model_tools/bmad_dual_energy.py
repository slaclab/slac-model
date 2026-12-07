"""SXR dual-energy predictive matching driven through a CU_SXR VA.

Builds a live CU_SXR virtual accelerator seeded from CU_HXR PVs
through the common linac, then re-seeded from CU_SXR PVs and matched
through the LTU. The public workflow is exposed as three functions:

* :func:`sxr_dual_energy_match` — instantiate the VA.
* :func:`sxr_dual_energy_match_gain` — apply HXR then SXR PV snapshots
  and energy-fudge each region to its EDES.
* :func:`sxr_dual_energy_match_beta` — run the final beta match and
  optionally push ``q_LTUS`` BCTRLs back to EPICS.
* :func:`apply_cu_sxr_dual_energy_match` — convenience wrapper that runs
  all three stages and plots the staged β/E comparison.

Each step accepts an optional caller-owned ``snapshots`` list that it
appends stage β/E tuples to; pass the same list to all three and then
to :func:`plot_beta_stages` to render. Bundles its own
``cu_get_edes`` and ``beta_match`` helpers.
"""

import logging

import numpy as np
import slac_db.device as dev
from slac_tools import epics_data

from slac_model.models.cu import get_cu_sxr_bmad_va
from slac_model.model_tools.bmad import cu_energy_fudge
from slac_model.live import get_model_pvs


logger = logging.getLogger(__name__)


def cu_get_edes(beampath):
    """Read L1/L2/L3 EDES energies (GeV) from EPICS for the given beampath."""
    l3_pv = {
        'CU_HXR': 'BEND:DMPH:400:EDES',
        'CU_SXR': 'BEND:DMPS:400:EDES',
    }[beampath]
    pvs = ['BEND:LI21:231:EDES', 'BEND:LI24:790:EDES', l3_pv]
    values = epics_data.get_live(pvs)
    return {
        'L1': values['BEND:LI21:231:EDES'],
        'L2': values['BEND:LI24:790:EDES'],
        'L3': values[l3_pv],
    }


def beta_match(tao, data, var, data_range, var_range):
    """Run Tao's optimizer to match a Tao datum in  `data[data_range]` 
    to design using using tao variable `var[var_range]`."""
    match_cmds = [
        f'show lat {data} -attr E_TOT',
        'veto var *',
        'veto dat *@*',
        f'use data {data}[{data_range}]',
        f'use var {var}[{var_range}]',
        'set global n_opti_cycles = 1212',
        f'set data {data}|meas = {data}|design',
        f'show data {data}',
    ]
    for cmd in match_cmds:
        tao.cmd(cmd)
    logger.info('beta_match starting optimizer')
    tao.cmd('run')
    tao.cmd('show merit')

def sxr_dual_energy_match(snapshots=None):
    """Instantiate the CU_SXR VA from BEGL2 to END.

    When ``snapshots`` is a list, append a ``("Design", out)`` entry
    where ``out`` is the dict returned by
    ``va.get(["s_ele", "a.beta", "b.beta", "e_tot"])`` so the caller
    can later render it with :func:`plot_beta_stages`.
    """
    logger.info("Generating Cu Linac Beamcode 1 LIVE model")
    va = get_cu_sxr_bmad_va(start_element="BEGL2", end_element="END")
    va.tao.cmd("set ele * field_master = False")
    if snapshots is not None:
        snapshots.append(("Design", va.get(["s_ele", "a.beta", "b.beta", "e_tot"])))
    return va


def sxr_dual_energy_match_gain(va, snapshots=None):
    """Apply live CU_HXR then CU_SXR PV snapshots and energy-fudge
    each region to its EDES.

    When ``snapshots`` is a list, a ``("CU_HXR", out)`` entry is
    appended after the HXR fudge.
    """
    hxr_devices = dev.get_devices(beampath="CU_HXR", device_type=["LCAV"])
    hxr_devices = hxr_devices[
        hxr_devices.index("K21_3"): hxr_devices.index("K30_8") + 1
    ]
    va.tao.cmd("set ele K26_3 IN_USE = 0")
    hxr_pvs = get_model_pvs(hxr_devices, beampath="CU_HXR")
    va.set(epics_data.get_live(hxr_pvs))
    cu_energy_fudge(cu_get_edes("CU_HXR"), va.tao)
    if snapshots is not None:
        va.update_state()
        snapshots.append(("CU_HXR", va.get(["s_ele", "a.beta", "b.beta", "e_tot"])))

    logger.info("Updating energy gain from Beamcode 2")
    va.tao.cmd("set ele BEGINNING:ENDCLTH_1 field_master=False")
    sxr_devices = dev.get_devices(beampath="CU_SXR", device_type=["LCAV"])
    sxr_devices = sxr_devices[sxr_devices.index("K21_3"):]
    sxr_pvs = get_model_pvs(sxr_devices, beampath="CU_SXR")
    va.set(epics_data.get_live(sxr_pvs))
    cu_energy_fudge(cu_get_edes("CU_SXR"), va.tao)


def sxr_dual_energy_match_beta(va, write_bctrl=False, snapshots=None):
    """Run the WS32B beta match via ``q_LTUS`` and (optionally)
    push each matched ``q_LTUS`` quad BCTRL back to EPICS.

    When ``snapshots`` is a list, a ``("CU_SXR", out)`` entry is
    appended after the beta match.
    """
    beta_match(va.tao, "WS32B", "q_LTUS", "1:4", "1:5")
    if snapshots is not None:
        va.update_state()
        snapshots.append(("CU_SXR", va.get(["s_ele", "a.beta", "b.beta", "e_tot"])))

    for quad in get_tao_var_ele_name(va, "q_LTUS"):
        quad_accessor = dev.build_accessor(quad)
        pv_bctrl = quad_accessor['bctrl']['cs_address']
        quad_bctrl = va.get([pv_bctrl])[pv_bctrl]
        logger.info("   %s %s: %7.2f", quad, pv_bctrl, quad_bctrl)
        if write_bctrl:
            import epics
            epics.caput(pv_bctrl, quad_bctrl)


def apply_cu_sxr_dual_energy_match(write_bctrl=False):
    """Run the full CU-SXR dual-energy predictive match end-to-end.

    Thin convenience wrapper that calls
    :func:`sxr_dual_energy_match`, :func:`sxr_dual_energy_match_gain`,
    and :func:`sxr_dual_energy_match_beta` in order, then renders the
    staged β/E comparison via :func:`plot_beta_stages` and shows the
    figures.

    Parameters
    ----------
    write_bctrl : bool, default False
        Forwarded to :func:`sxr_dual_energy_match_beta`; when ``True``
        pushes matched ``q_LTUS`` quad BCTRLs to EPICS.
    """
    import matplotlib.pyplot as plt

    snapshots = []
    va = sxr_dual_energy_match(snapshots=snapshots)
    sxr_dual_energy_match_gain(va, snapshots=snapshots)
    sxr_dual_energy_match_beta(va, write_bctrl=write_bctrl, snapshots=snapshots)
    plot_beta_stages(snapshots)
    plt.show()


def get_tao_var_ele_name(va, tao_variable, useit_opt=True):
    """Return Bmad element names for entries in Tao variable
    ``tao_variable`` whose ``useit_opt`` flag matches input."""
    return [
        row["ele_name"]
        for row in va.tao.var_v1_array(tao_variable)["data"]
        if row.get("useit_opt") == useit_opt
    ]


def plot_beta_stages(snapshots):
    """Plot β_x(s), β_y(s), and E_tot(s) for a sequence of named snapshots.

    `e_tot` is reported by the VA in eV; it is scaled by 1e-9 for the
    Energy panel so the y-axis reads in GeV.

    Parameters
    ----------
    snapshots : list[tuple[str, dict]]
        Ordered list of ``(label, out)`` pairs where ``out`` is the dict
        returned by ``va.get(["s_ele", "a.beta", "b.beta", "e_tot"])``.

    Returns
    -------
    tuple[matplotlib.figure.Figure, ...]
        ``(fig_x, fig_y, fig_e)`` — β_x, β_y, and Energy figures.
    """
    import matplotlib.pyplot as plt

    panels = [
        ("a.beta", "β_x [m]", "β_x vs s", 1.0),
        ("b.beta", "β_y [m]", "β_y vs s", 1.0),
        ("e_tot", "Energy [GeV]", "Energy", 1e-9),
    ]
    figs = []
    for key, ylabel, title, scale in panels:
        fig = plt.figure(figsize=(10, 6))
        for label, out in snapshots:
            plt.plot(out["s_ele"], np.asarray(out[key]) * scale, label=label)
        plt.xlabel("s [m]")
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.grid(True)
        figs.append(fig)
    return tuple(figs)
