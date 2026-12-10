# %% {Imports}
import matplotlib.pyplot as plt
import numpy as np

from qm.qua import *
from qm.qua.lib import Cast

from qualang_tools.multi_user import qm_session
from qualang_tools.results import fetching_tool, progress_counter

from qualibrate import QualibrationNode
from calibration_utils.shared import _get_pair
from calibration_utils.common_utils.gef_metrics import gef_fidelity, rotate_iq
from calibration_utils.qubit_gef_thresholds import Parameters
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from quam_config import Quam

# %% {Node initialisation}
description = """
        QUBIT g/e/f READOUT THRESHOLD CALIBRATION (37)

NOTE: If your system already has a GEF IQ blobs calibration node (node 10 or
similar) that stores qubit.gef_g_ef_threshold, qubit.gef_ge_f_threshold and
qubit.gef_f_is_below_ge_f, you do NOT need this node — _fock_prep_qua_sfp reads
those fields directly.  Run this node only if those fields are absent.

Calibrates the two IQ-plane thresholds needed for the 3-state (|g⟩, |e⟩, |f⟩)
single-shot discrimination used by the SFP feedforward protocol:

  g_ef_threshold  — I threshold: I ≤ threshold → |g⟩ (sideband succeeded).
  ge_f_threshold  — Q threshold separating |e⟩ from |f⟩ once |g⟩ is excluded.
  f_is_below_ge_f — True if |f⟩ gives Q below ge_f_threshold (check your system).

Sequence (num_shots single shots per state):
  1. Reset qubit.  Measure →  g blob  (I_g, Q_g)
  2. Reset + x180.  Measure →  e blob  (I_e, Q_e)
  3. Reset + x180 + EF_x180.  Measure →  f blob  (I_f, Q_f)

Analysis:
  - Finds optimal binary I-threshold (g vs {e,f}) and Q-threshold ({g,e} vs f)
    by minimising false-detection count.
  - Results stored as qubit.gef_g_ef_threshold, qubit.gef_ge_f_threshold,
    qubit.gef_f_is_below_ge_f (same field names as the existing GEF node).

Prerequisites:
  - Qubit ge and ef transitions calibrated (nodes 01–10 and ef spectroscopy/Rabi).
"""

node = QualibrationNode[Parameters, Quam](
    name="14_qubit_gef_thresholds",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # node.parameters.mode_name = "alice"
    # node.parameters.num_shots = 10000
    pass


node.machine = Quam.load()


# %% {Create QUA program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    node.namespace["qubits"] = qubits = get_qubits(node)
    qubit_list = list(qubits)
    if len(qubit_list) != 1:
        raise ValueError(
            f"14_qubit_gef_thresholds expects exactly one qubit, got {len(qubit_list)}."
        )
    qubit = qubit_list[0]
    node.namespace["qubit"] = qubit

    pair = _get_pair(node)
    node.namespace["pair"] = pair
    if pair is None:
        raise ValueError(
            f"No CavityTransmonPair found for mode '{node.parameters.mode_name}'. "
            "Check mode_name parameter."
        )

    n_avg = node.parameters.num_shots
    # EF frequency at Fock |0⟩ (no photons during qubit calibration)
    ef_if_0 = pair.ef_if_at_fock(qubit, 0)
    ge_if_0 = pair.ge_if_at_fock(qubit, 0)
    node.namespace["ge_if_0"] = ge_if_0
    node.namespace["ef_if_0"] = ef_if_0

    with program() as node.namespace["qua_program"]:
        n = declare(int)
        Ig = declare(fixed)
        Qg = declare(fixed)
        Ie = declare(fixed)
        Qe = declare(fixed)
        If_ = declare(fixed)
        Qf = declare(fixed)

        Ig_st = declare_stream()
        Qg_st = declare_stream()
        Ie_st = declare_stream()
        Qe_st = declare_stream()
        If_st = declare_stream()
        Qf_st = declare_stream()
        n_st = declare_stream()

        node.machine.initialize_qpu(target=qubit)

        with for_(n, 0, n < n_avg, n + 1):
            save(n, n_st)

            # --- Ground state |g⟩ ---
            qubit.reset(node.parameters.reset_type, node.parameters.simulate, log_callable=node.log)
            align()
            qubit.resonator.measure("readout", qua_vars=(Ig, Qg))
            save(Ig, Ig_st)
            save(Qg, Qg_st)
            qubit.resonator.wait(qubit.resonator.depletion_time // 4)

            # --- Excited state |e⟩ ---
            qubit.reset(node.parameters.reset_type, node.parameters.simulate, log_callable=node.log)
            align()
            qubit.xy.update_frequency(ge_if_0)
            qubit.xy.play("x180")
            align(qubit.xy.name, qubit.resonator.name)
            qubit.resonator.measure("readout", qua_vars=(Ie, Qe))
            save(Ie, Ie_st)
            save(Qe, Qe_st)
            qubit.resonator.wait(qubit.resonator.depletion_time // 4)

            # --- Second-excited state |f⟩ ---
            qubit.reset(node.parameters.reset_type, node.parameters.simulate, log_callable=node.log)
            align()
            qubit.xy.update_frequency(ge_if_0)
            qubit.xy.play("x180")
            qubit.xy.update_frequency(ef_if_0)
            qubit.xy.play("EF_x180")
            align(qubit.xy.name, qubit.resonator.name)
            qubit.resonator.measure("readout", qua_vars=(If_, Qf))
            save(If_, If_st)
            save(Qf, Qf_st)
            qubit.resonator.wait(qubit.resonator.depletion_time // 4)

        with stream_processing():
            n_st.save("n")
            Ig_st.save_all("Ig")
            Qg_st.save_all("Qg")
            Ie_st.save_all("Ie")
            Qe_st.save_all("Qe")
            If_st.save_all("If")
            Qf_st.save_all("Qf")


# %% {Simulate}
@node.run_action(
    skip_if=node.parameters.load_data_id is not None or not node.parameters.simulate
)
def simulate_qua_program(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    samples, fig, wf_report = simulate_and_plot(
        qmm, config, node.namespace["qua_program"], node.parameters
    )
    node.results["simulation"] = {"figure": fig, "wf_report": wf_report.to_dict()}


# %% {Execute}
@node.run_action(
    skip_if=node.parameters.load_data_id is not None or node.parameters.simulate
)
def execute_qua_program(node: QualibrationNode[Parameters, Quam]):
    qmm = node.machine.connect()
    config = node.machine.generate_config()
    n_avg = node.parameters.num_shots

    node.log("Executing g/e/f single-shot readout calibration …")
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        job = qm.execute(node.namespace["qua_program"])
        results = fetching_tool(
            job,
            data_list=["n", "Ig", "Qg", "Ie", "Qe", "If", "Qf"],
            mode="live",
        )
        while results.is_processing():
            n, Ig, Qg, Ie, Qe, If_, Qf = results.fetch_all()
            progress_counter(n, n_avg, start_time=results.get_start_time())
        n, Ig, Qg, Ie, Qe, If_, Qf = results.fetch_all()
        node.log(job.execution_report())

    node.results["Ig"] = Ig.tolist()
    node.results["Qg"] = Qg.tolist()
    node.results["Ie"] = Ie.tolist()
    node.results["Qe"] = Qe.tolist()
    node.results["If"] = If_.tolist()
    node.results["Qf"] = Qf.tolist()


# %% {Load historical data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    load_data_id = node.parameters.load_data_id
    node.load_from_id(load_data_id)
    node.parameters.load_data_id = load_data_id


# %% {Analyse data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    """Derive the two-cut thresholds in the ge-rotated frame.

    Both cuts and the fidelity come from the shared `gef_metrics` helpers, so this node,
    node 15 (iq_blobs_gef) and the readout-optimisation nodes all use one classifier:
    an exact rate-normalised threshold search, and an e/f cut whose direction is measured
    rather than assumed.
    """
    Ig = np.asarray(node.results["Ig"])
    Qg = np.asarray(node.results["Qg"])
    Ie = np.asarray(node.results["Ie"])
    Qe = np.asarray(node.results["Qe"])
    If_ = np.asarray(node.results["If"])
    Qf = np.asarray(node.results["Qf"])

    res = gef_fidelity(Ig, Qg, Ie, Qe, If_, Qf)
    cm = res.confusion  # rows = prepared [g, e, f], columns = measured

    # `gef_rotation_angle` is stored in node 15's convention, z * exp(-1j * theta),
    # whereas gef_metrics rotates by exp(+1j * angle). They are the same rotation with
    # opposite sign, so the stored value must be negated or the consumer rotates backwards.
    node.results["gef_rotation_angle"] = -res.angle
    node.results["g_ef_threshold"] = res.t_i
    node.results["ge_f_threshold"] = res.t_q
    node.results["gef_f_is_below_ge_f"] = res.f_is_below
    node.results["confusion_matrix"] = cm.tolist()
    node.results["gef_fidelity"] = res.fidelity
    node.results["gef_assignment_fidelity"] = res.assignment_fidelity

    node.results["g_assignment_fidelity"] = float(cm[0, 0])
    node.results["e_assignment_fidelity"] = float(cm[1, 1])
    node.results["f_assignment_fidelity"] = float(cm[2, 2])
    node.results["ef_false_ground_rate"] = float(0.5 * (cm[1, 0] + cm[2, 0]))

    node.log(
        f"ge rotation = {np.degrees(-res.angle):.2f} deg | "
        f"g_ef_threshold = {res.t_i:.6f} | ge_f_threshold = {res.t_q:.6f} "
        f"({'f below e' if res.f_is_below else 'f above e'} in rotated Q)"
    )
    node.log(
        f"P(g|g)={cm[0, 0]:.4f}  P(e|e)={cm[1, 1]:.4f}  P(f|f)={cm[2, 2]:.4f}  ->  "
        f"GEF fidelity {res.fidelity * 100:.2f} % (chance-corrected), "
        f"mean assignment {res.assignment_fidelity * 100:.2f} %"
    )
    # Chance level of the chance-corrected metric is 0, i.e. assignment fidelity 1/3.
    succeeded = np.isfinite(res.assignment_fidelity) and res.assignment_fidelity > 1.0 / 3.0
    node.outcomes = {"thresholds": "successful" if succeeded else "failed"}


# %% {Plot data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    """Plot in the rotated frame, which is the frame the thresholds live in."""
    angle = -node.results["gef_rotation_angle"]  # back to the gef_metrics convention
    Ig, Qg = rotate_iq(np.asarray(node.results["Ig"]), np.asarray(node.results["Qg"]), angle)
    Ie, Qe = rotate_iq(np.asarray(node.results["Ie"]), np.asarray(node.results["Qe"]), angle)
    If_, Qf = rotate_iq(np.asarray(node.results["If"]), np.asarray(node.results["Qf"]), angle)

    g_ef_thr = node.results["g_ef_threshold"]
    ge_f_thr = node.results["ge_f_threshold"]
    f_is_below = node.results["gef_f_is_below_ge_f"]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    # IQ scatter
    ax = axes[0]
    ax.scatter(Ig, Qg, s=1, alpha=0.3, label="|g⟩", color="C0")
    ax.scatter(Ie, Qe, s=1, alpha=0.3, label="|e⟩", color="C1")
    ax.scatter(If_, Qf, s=1, alpha=0.3, label="|f⟩", color="C2")
    ax.axvline(g_ef_thr, color="C0", linestyle="--", label=f"g_ef_thr={g_ef_thr:.4f}")
    ax.axhline(ge_f_thr, color="C2", linestyle="--",
               label=f"ge_f_thr={ge_f_thr:.4f} ({'f below' if f_is_below else 'f above'})")
    ax.set_xlabel("rotated I  (g/e separation lies along this axis, g on the low side)")
    ax.set_ylabel("rotated Q  (e/f separation lies along this axis)")
    ax.set_title("Decision boundaries\ncut 1: I ≤ g_ef_thr → g;  cut 2 (non-g only): Q splits e from f")
    ax.legend(loc="best", markerscale=5, fontsize=8)

    # I-axis histograms (g vs ef)
    ax2 = axes[1]
    bins = np.linspace(
        min(Ig.min(), Ie.min(), If_.min()),
        max(Ig.max(), Ie.max(), If_.max()),
        100,
    )
    ax2.hist(Ig, bins=bins, alpha=0.5, label="|g⟩", color="C0", density=True)
    ax2.hist(Ie, bins=bins, alpha=0.5, label="|e⟩", color="C1", density=True)
    ax2.hist(If_, bins=bins, alpha=0.5, label="|f⟩", color="C2", density=True)
    ax2.axvline(g_ef_thr, color="k", linestyle="--", label=f"g_ef_thr={g_ef_thr:.4f}")
    ax2.set_xlabel("rotated I")
    ax2.set_ylabel("Density")
    ax2.set_title("Cut 1 — g vs {e, f}\ne and f are pooled here; they are separated by cut 2")
    ax2.legend(fontsize=8)

    # Q-axis histograms (e vs f) — the cut whose direction used to be assumed
    ax3 = axes[2]
    binsq = np.linspace(min(Qe.min(), Qf.min()), max(Qe.max(), Qf.max()), 100)
    ax3.hist(Qe, bins=binsq, alpha=0.5, label="|e⟩", color="C1", density=True)
    ax3.hist(Qf, bins=binsq, alpha=0.5, label="|f⟩", color="C2", density=True)
    ax3.axvline(ge_f_thr, color="k", linestyle="--", label=f"ge_f_thr={ge_f_thr:.4f}")
    ax3.set_xlabel("rotated Q")
    ax3.set_ylabel("Density")
    ax3.set_title(
        f"Cut 2 — e vs f (applied only to non-g shots)\n"
        f"f measured {'BELOW' if f_is_below else 'ABOVE'} e: "
        f"Q ≤ thr → {'f' if f_is_below else 'e'},  Q > thr → {'e' if f_is_below else 'f'}"
    )
    ax3.legend(fontsize=8)

    fid = node.results["gef_fidelity"]
    assign = node.results["gef_assignment_fidelity"]
    fig.suptitle(
        f"GEF two-cut thresholds — {fid * 100:.1f}% chance-corrected (0% = random)  |  "
        f"{assign * 100:.1f}% mean assignment (33.3% = random)",
        fontsize=11,
    )
    plt.tight_layout()
    plt.show()
    node.results["figures"] = {"gef_blobs": fig}


# %% {Update state}
@node.run_action(skip_if=node.parameters.simulate)
def update_state(node: QualibrationNode[Parameters, Quam]):
    qubit = node.namespace.get("qubit")
    if qubit is None:
        node.log("WARNING: no qubit found — cannot update QuAM state.")
        return

    if node.outcomes.get("thresholds") != "successful":
        node.log("WARNING: discrimination no better than chance — not writing thresholds.")
        return

    g_ef_thr = node.results["g_ef_threshold"]
    ge_f_thr = node.results["ge_f_threshold"]
    # Measured during the analysis, in the same rotated frame as the thresholds, rather
    # than re-derived here from unrotated Q against a g+e cloud that the cut never sees.
    f_is_below = node.results["gef_f_is_below_ge_f"]
    rotation_angle = node.results["gef_rotation_angle"]

    with node.record_state_updates():
        # Write to the same fields used by the GEF IQ blobs node so that
        # _fock_prep_qua_sfp can find them via qubit.gef_* attributes.
        qubit.gef_rotation_angle = rotation_angle
        qubit.gef_g_ef_threshold = g_ef_thr
        qubit.gef_ge_f_threshold = ge_f_thr
        qubit.gef_f_is_below_ge_f = f_is_below

    node.log(
        f"Updated qubit '{qubit.name}': "
        f"gef_rotation_angle={rotation_angle:.6f}, "
        f"gef_g_ef_threshold={g_ef_thr:.6f}, "
        f"gef_ge_f_threshold={ge_f_thr:.6f}, "
        f"gef_f_is_below_ge_f={f_is_below}"
    )


# %% {Save results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()
