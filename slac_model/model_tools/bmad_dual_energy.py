"""SXR dual-energy predictive matching driven through a CU_SXR VA.

Builds a live CU_SXR virtual accelerator seeded from CU_HXR energy PVs
through the common linac, then re-seeded from CU_SXR PVs and matched
through the LTUS. The public workflow is exposed as:

* :func:`cu_get_edes` — read L1/L2/L3 EDES energies from EPICS for a given beampath.
* :func:`beta_match` — run Tao's optimizer to match a datum to design using a specified variable.
* :func:`sxr_dual_energy_match_gain` — apply HXR then SXR PV snapshots and energy-fudge each region to its EDES.
* :func:`sxr_dual_energy_match_beta` — run the final beta match.
* :func:`get_tao_var_ele_name` — return Bmad element names for entries in a Tao variable whose ``useit_opt`` flag matches input.
* :func:`get_q_ltus_bctrls` — view the matched ``q_LTUS`` BCTRLs without touching EPICS.
* :func:`create_cu_sxr_dual_energy_va` — instantiate the CU_SXR dual-energy virtual accelerator.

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
    to design using tao variable `var[var_range]`.
    
    Parameters
    ----------
    tao : Tao
        The Tao instance controlling the virtual accelerator.
    data : str
        The name of the Tao datum to match.
    var : str
        The name of the Tao variable to use for matching.
    data_range : str
        The range of the datum to consider, e.g., "1:10".
    var_range : str
        The range of the variable to consider, e.g., "1:5".
    
    """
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


def sxr_dual_energy_match_gain(sxr_va, snapshots=None):
    """Apply live CU_HXR then CU_SXR energy gain PV snapshots and 
    energy-fudge each region to its EDES.  
    
    The linac quads on the live machine are assumed to be scaled by 
    LEM to the CU_HXR energy. This algorithm scales
    the design lattice to the CU_HXR energy using that line's energy gains 
    (cu_energy_fudge with field_master = False) then sets field_master to True
    so that the sxr_va quads stay at CU_HXR energy settings and updates the 
    sxr_va energy gain profile with CU_SXR energy gain pv values. 

    When ``snapshots`` is a list, a ``("CU_HXR", out)`` entry is
    appended after the HXR fudge.

    Parameters
    ----------
    sxr_va : VA
        The SXR virtual accelerator to be updated and energy-fudged.
    snapshots : list, optional
        A list to which snapshot data will be appended, by default None.

    """
    sxr_va.tao.cmd("set ele * field_master = False")
    sxr_devices = dev.get_devices(beampath="CU_HXR", device_type=["LCAV"])
    sxr_devices = sxr_devices[
        sxr_devices.index("K21_3"): sxr_devices.index("K30_8") + 1
    ]
    sxr_va.tao.cmd("set ele K26_3 IN_USE = 0")

    #Shared linac CU_HXR energy gain PVs:
    hxr_pvs = get_model_pvs(sxr_devices, beampath="CU_HXR")
    sxr_va.set(epics_data.get_live(hxr_pvs))
    cu_energy_fudge(cu_get_edes("CU_HXR"), sxr_va.tao)

    if snapshots is not None:
        sxr_va.update_state()
        snapshots.append(("CU_HXR", sxr_va.get(["s_ele", "a.beta", "b.beta", "e_tot"])))
   
    # Now update va with energy gain profile from CU_SXR, leaving quads at CU_HXR
    # solution via field_master = True
    logger.info("Updating energy gain from Beamcode 2")
    sxr_va.tao.cmd("set ele BEGINNING:ENDCLTH_1 field_master=True")
    sxr_pvs = get_model_pvs(sxr_devices, beampath="CU_SXR")
    sxr_va.set(epics_data.get_live(sxr_pvs))
    cu_energy_fudge(cu_get_edes("CU_SXR"), sxr_va.tao)



def sxr_dual_energy_match_beta(sxr_va, snapshots=None):
    """Run the WS32B beta match via ``q_LTUS``.

    When ``snapshots`` is a list, a ``("CU_SXR", out)`` entry is
    appended after the beta match.

    Parameters
    ----------
    sxr_va : VA
        The SXR virtual accelerator containing the elements to be matched.
    snapshots : list, optional
        A list to which snapshot data will be appended, by default None.

    """
    beta_match(sxr_va.tao, "WS32B", "q_LTUS", "1:4", "1:5")
    if snapshots is not None:
        sxr_va.update_state()
        snapshots.append(("CU_SXR", sxr_va.get(["s_ele", "a.beta", "b.beta", "e_tot"])))


def get_tao_var_ele_name(va, tao_variable, useit_opt=True):
    """Return Bmad element names for entries in Tao variable
    ``tao_variable`` whose ``useit_opt`` flag matches input.
    
    Parameters
    ----------
    va : VA
        The virtual accelerator containing the Tao variable.
    tao_variable : str
        The name of the Tao variable to inspect.
    useit_opt : bool, optional
        The value of the ``useit_opt`` flag to match, by default True.

    Returns
    -------
    list[str]
        A list of Bmad element names matching the criteria.
    
    """
    return [
        row["ele_name"]
        for row in va.tao.var_v1_array(tao_variable)["data"]
        if row.get("useit_opt") == useit_opt
    ]

def get_q_ltus_bctrls(sxr_va):
    """Return the matched ``q_LTUS`` BCTRL settings as ``{pv_bctrl: value}``.

    Parameters
    ----------
    sxr_va : VA
        The SXR virtual accelerator containing the ``q_LTUS`` elements.

    Returns
    -------
    dict
        A dictionary mapping BCTRL PV addresses to their matched values.

    """
    names = []
    for quad in get_tao_var_ele_name(sxr_va, "q_LTUS"):
        names.append(dev.build_accessor(quad)['bctrl']['cs_address'])

    return sxr_va.get(names)

def create_cu_sxr_dual_energy_va(
    start_element="BEGL2",
    end_element="END",
):
    """Create and run the full CU-SXR dual-energy predictive match.

    Creates a SXR VA and runs the full dual-energy predictive match sequence, including gain and beta matching.

    Parameters
    ----------
    start_element : str, optional
        The starting element for the VA, by default "BEGL2".
    end_element : str, optional
        The ending element for the VA, by default "END".

    Returns
    -------
    sxr_va : VA
        The matched SXR VA after the full dual-energy predictive match.
    snapshots : list[tuple[str, dict]]
        The list of snapshots collected during the match. Can be used for plotting via `plot_beta_stages`.
    """
    # store snapshots of the VA state during the match
    snapshots = []

    # create the VA
    logger.info("Generating Cu Linac Beamcode 1 LIVE model")
    sxr_va = get_cu_sxr_bmad_va(start_element=start_element, end_element=end_element)    
    snapshots.append(("Design", sxr_va.get(["s_ele", "a.beta", "b.beta", "e_tot"])))

    logger.info("Running CU-SXR dual-energy gain match")
    sxr_dual_energy_match_gain(sxr_va, snapshots=snapshots)

    logger.info("Running CU-SXR dual-energy beta match")
    sxr_dual_energy_match_beta(sxr_va, snapshots=snapshots)

    return sxr_va, snapshots


def plot_beta_stages(snapshots):
    """Plot β_x(s), β_y(s), and E_tot(s) for a sequence of named snapshots.

    `e_tot` is reported by the VA in eV; it is scaled by 1e-9 for the
    Energy panel so the y-axis reads in GeV.

    Parameters
    ----------
    snapshots : list[tuple[str, dict]]
        Ordered list of ``(label, out)`` pairs where ``out`` is the dict
        returned by ``sxr_va.get(["s_ele", "a.beta", "b.beta", "e_tot"])``.

    Returns
    -------
    tuple[matplotlib.figure.Figure, numpy.ndarray]
        ``(fig, ax)`` — the figure and a length-3 array of Axes
        (β_x, β_y, Energy from top to bottom).
    """
    import matplotlib.pyplot as plt

    panels = [
        ("a.beta", "β_x [m]", "β_x vs s", 1.0),
        ("b.beta", "β_y [m]", "β_y vs s", 1.0),
        ("e_tot", "Energy [GeV]", "Energy", 1e-9),
    ]
    fig, ax = plt.subplots(3, 1, sharex=True, sharey=False, figsize=(10, 12))
    for a, (key, ylabel, title, scale) in zip(ax, panels):
        for label, out in snapshots:
            a.plot(out["s_ele"], np.asarray(out[key]) * scale, label=label)
        a.set_ylabel(ylabel)
        a.set_title(title)
        a.legend()
        a.grid(True)
    ax[-1].set_xlabel("s [m]")
    return fig, ax
