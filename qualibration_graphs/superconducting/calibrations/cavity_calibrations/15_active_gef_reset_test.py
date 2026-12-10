# %% {Imports}
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from qm.qua import *
from qm.qua.lib import Cast

from qualang_tools.multi_user import qm_session
from qualang_tools.results import fetching_tool, progress_counter

from qualibrate import QualibrationNode
from calibration_utils.active_gef_reset_test import Parameters
from qualibration_libs.parameters import get_qubits
from qualibration_libs.runtime import simulate_and_plot
from quam_config import Quam

# %% {Node initialisation}
description = """
        ACTIVE GEF RESET TEST (38)

Characterises the efficiency of qubit.reset_qubit_active_gef() by running six
experiments (Taeyoon 3_6_transmon_active_reset_test style):

  Prepared state  |  Reset applied  |  Expected outcome
  ─────────────────────────────────────────────────────
      |g⟩         |  No             |  ~thermal Pe (baseline)
      |g⟩         |  Yes            |  Pe ≈ 0  (no spurious flips)
      |e⟩         |  No             |  Pe ≈ 1  (pure excited)
      |e⟩         |  Yes            |  Pe ≈ 0  (correctly reset)
      |f⟩         |  No             |  Pe ≈ ?  (leakage, not in ge subspace)
      |f⟩         |  Yes            |  Pe ≈ 0  (f→e→g corrected)

For each case the raw IQ is collected (at the GEF-optimised readout frequency)
and classified using the nearest-centre rule from qubit.resonator.gef_centers.

Sequence per shot (6 back-to-back sub-experiments):
  1. Thermalize qubit.
  2. Optionally prepare |e⟩ (x180) or |f⟩ (x180 + EF_x180).
  3. Optionally call reset_qubit_active_gef().
  4. Shift resonator to GEF_frequency_shift, measure I/Q, restore frequency.
  5. Wait resonator depletion.

Analysis:
  Histogram the classified state (0=g, 1=e, 2=f) for each of the 6 cases.
  Plot: 6 IQ scatter panels + bar-chart summary of P(g/e/f).

No state updates — this is a diagnostic/verification node.

Prerequisites:
  - Node 14/15 (GEF IQ blobs): qubit.resonator.gef_centers and GEF_frequency_shift calibrated.
  - EF_x180 operation calibrated on qubit.xy.
"""

node = QualibrationNode[Parameters, Quam](
    name="15_active_gef_reset_test",
    description=description,
    parameters=Parameters(),
)


@node.run_action(skip_if=node.modes.external)
def custom_param(node: QualibrationNode[Parameters, Quam]):
    # node.parameters.num_shots = 5000
    pass


node.machine = Quam.load()

# Case labels — order must match QUA program stream order
CASES = [
    ("g", False),
    ("g", True),
    ("e", False),
    ("e", True),
    ("f", False),
    ("f", True),
]
CASE_LABELS = [
    "|g⟩  no reset",
    "|g⟩  reset",
    "|e⟩  no reset",
    "|e⟩  reset",
    "|f⟩  no reset",
    "|f⟩  reset",
]
N_CASES = len(CASES)


# %% {Create QUA program}
@node.run_action(skip_if=node.parameters.load_data_id is not None)
def create_qua_program(node: QualibrationNode[Parameters, Quam]):
    node.namespace["qubits"] = qubits = get_qubits(node)
    qubit_list = list(qubits)
    if len(qubit_list) != 1:
        raise ValueError(
            f"15_active_gef_reset_test expects exactly one qubit, got {len(qubit_list)}."
        )
    qubit = qubit_list[0]
    node.namespace["qubit"] = qubit

    n_avg = node.parameters.num_shots

    # Frequencies resolved at Python time
    ge_if = int(qubit.xy.intermediate_frequency)
    ef_if = ge_if + int(qubit.anharmonicity)
    gef_shift = int(getattr(qubit.resonator, "GEF_frequency_shift", 0) or 0)
    std_rr_if = int(qubit.resonator.intermediate_frequency)
    gef_rr_if = std_rr_if + gef_shift

    node.namespace["ge_if"] = ge_if
    node.namespace["ef_if"] = ef_if
    node.namespace["gef_rr_if"] = gef_rr_if
    node.namespace["std_rr_if"] = std_rr_if

    gef_centers = getattr(qubit.resonator, "gef_centers", None)
    if not gef_centers:
        raise ValueError(
            "qubit.resonator.gef_centers not found. "
            "Run node 15 (iq_blobs_gef) first."
        )

    with program() as node.namespace["qua_program"]:
        n = declare(int)
        I = declare(fixed)
        Q = declare(fixed)
        n_st = declare_stream()

        # One pair of (I_st, Q_st) per case
        I_sts = [declare_stream() for _ in range(N_CASES)]
        Q_sts = [declare_stream() for _ in range(N_CASES)]

        node.machine.initialize_qpu(target=qubit)

        with for_(n, 0, n < n_avg, n + 1):
            save(n, n_st)

            for case_idx, (prep_state, do_reset) in enumerate(CASES):
                # ── 1. Thermalize ──────────────────────────────────────────
                qubit.reset(
                    node.parameters.reset_type,
                    node.parameters.simulate,
                    log_callable=node.log,
                )
                # Extra wait so |f>→|e>→|g> decay chain fully thermalizes
                qubit.xy.wait(qubit.thermalization_time // 4)
                align()

                # ── 2. Prepare target state ────────────────────────────────
                if prep_state == "e":
                    qubit.xy.update_frequency(ge_if)
                    qubit.xy.play("x180")
                    align()
                elif prep_state == "f":
                    qubit.xy.update_frequency(ge_if)
                    qubit.xy.play("x180")
                    qubit.xy.update_frequency(ef_if)
                    qubit.xy.play("EF_x180")
                    qubit.xy.update_frequency(ge_if)
                    align()

                # ── 3. Optional GEF active reset ───────────────────────────
                if do_reset:
                    qubit.reset_qubit_active_gef()
                    align()

                # ── 4. GEF single-shot readout ─────────────────────────────
                # Must mirror readout_state_gef() exactly — same pulse, same
                # frequency shift — or the I/Q lands on a different scale than
                # gef_centers and the classification below is meaningless.
                qubit.resonator.update_frequency(gef_rr_if)
                qubit.resonator.measure(
                    node.parameters.operation, qua_vars=(I, Q)
                )
                qubit.resonator.update_frequency(std_rr_if)
                qubit.resonator.wait(qubit.resonator.depletion_time // 4)

                save(I, I_sts[case_idx])
                save(Q, Q_sts[case_idx])
                align()

        with stream_processing():
            n_st.save("n")
            for ci in range(N_CASES):
                I_sts[ci].save_all(f"I_{ci}")
                Q_sts[ci].save_all(f"Q_{ci}")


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
    data_keys = ["n"] + [f"I_{ci}" for ci in range(N_CASES)] + [f"Q_{ci}" for ci in range(N_CASES)]

    node.log(f"Running active GEF reset test — {N_CASES} cases × {n_avg} shots …")
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        job = qm.execute(node.namespace["qua_program"])
        results = fetching_tool(job, data_list=data_keys, mode="live")
        while results.is_processing():
            fetched = results.fetch_all()
            progress_counter(fetched[0], n_avg, start_time=results.get_start_time())
        fetched = results.fetch_all()
        node.log(job.execution_report())

    n_val, *iq_arrays = fetched
    for ci in range(N_CASES):
        node.results[f"I_{ci}"] = iq_arrays[ci].tolist()
        node.results[f"Q_{ci}"] = iq_arrays[N_CASES + ci].tolist()


# %% {Load historical data}
@node.run_action(skip_if=node.parameters.load_data_id is None)
def load_data(node: QualibrationNode[Parameters, Quam]):
    load_data_id = node.parameters.load_data_id
    node.load_from_id(load_data_id)
    node.parameters.load_data_id = load_data_id


# %% {Analyse data}
@node.run_action(skip_if=node.parameters.simulate)
def analyse_data(node: QualibrationNode[Parameters, Quam]):
    qubit = node.namespace.get("qubit")
    if qubit is None:
        from qualibration_libs.parameters import get_qubits
        qubit = list(get_qubits(node))[0]

    gef_centers = np.array(qubit.resonator.gef_centers)  # shape (3, 2): [g, e, f] × [I, Q]

    # ── Guard: the |g⟩ no-reset cloud must land on the stored |g⟩ centre ──────
    # If it does not, the verification readout is not the pulse/frequency that
    # gef_centers was calibrated with, and every percentage below is garbage —
    # typically all six cases report identical populations.
    # save_all() returns (N, 1) columns — ravel so shapes are unambiguous.
    I0 = np.asarray(node.results["I_0"]).ravel()
    Q0 = np.asarray(node.results["Q_0"]).ravel()
    offset = float(np.hypot(I0.mean() - gef_centers[0][0], Q0.mean() - gef_centers[0][1]))
    spread = float(np.hypot(I0.std(), Q0.std()))
    node.results["g_centre_offset"] = {"offset": offset, "cloud_spread": spread}
    if offset > spread:
        node.log(
            f"WARNING: the |g> no-reset cloud sits {offset:.3e} away from the stored "
            f"|g> centre (cloud spread is only {spread:.3e}). gef_centers was "
            f"calibrated with a different readout than '{node.parameters.operation}' "
            f"at IF+{int(getattr(qubit.resonator, 'GEF_frequency_shift', 0) or 0)} Hz. "
            f"Re-run node 15 (iq_blobs_gef) with the same operation, or fix the "
            f"'operation' parameter. Classification below is NOT trustworthy."
        )

    def classify_nearest(I_arr, Q_arr):
        """Classify each shot as 0/1/2 (g/e/f) by nearest blob centre (L1)."""
        IQ = np.stack([I_arr, Q_arr], axis=-1)  # (N, 2)
        dists = np.sum(np.abs(IQ[:, None, :] - gef_centers[None, :, :]), axis=-1)  # (N, 3)
        return np.argmin(dists, axis=-1)

    results_summary = {}
    for ci, label in enumerate(CASE_LABELS):
        I_arr = np.asarray(node.results[f"I_{ci}"])
        Q_arr = np.asarray(node.results[f"Q_{ci}"])
        states = classify_nearest(I_arr, Q_arr)
        pg = float(np.mean(states == 0))
        pe = float(np.mean(states == 1))
        pf = float(np.mean(states == 2))
        results_summary[label] = {"P_g": pg, "P_e": pe, "P_f": pf}
        node.log(f"{label:20s}  P(g)={pg*100:5.1f}%  P(e)={pe*100:5.1f}%  P(f)={pf*100:5.1f}%")

    node.results["classification"] = results_summary
    node.outcomes = {"reset_test": "successful"}


# %% {Plot data}
@node.run_action(skip_if=node.parameters.simulate)
def plot_data(node: QualibrationNode[Parameters, Quam]):
    qubit = node.namespace.get("qubit")
    if qubit is None:
        from qualibration_libs.parameters import get_qubits
        qubit = list(get_qubits(node))[0]

    gef_centers = np.array(qubit.resonator.gef_centers)
    summary = node.results["classification"]

    # NOTE: qubit.gef_g_ef_threshold / gef_ge_f_threshold are deliberately NOT drawn
    # here. Those live in node 14's *rotated* frame (qubit.gef_rotation_angle) and are
    # measured at the *unshifted* resonator IF, so overlaying them on raw GEF-shifted
    # I/Q produces regions that contradict the populations printed above them.
    # The shading below is the actual rule readout_state_gef() applies in QUA:
    # L1 (Manhattan) nearest centre, so it always agrees with the percentages.

    # ── IQ scatter: 3 rows × 2 cols (no-reset | reset) ────────────────────
    fig_iq, axes = plt.subplots(3, 2, figsize=(11, 14))
    fig_iq.suptitle("GEF Active Reset Test — IQ scatter", fontsize=14, fontweight="bold")

    state_colors = ["#4586E6", "#FFA600", "#51A351"]  # g=blue, e=orange, f=green
    state_names = ["|g⟩", "|e⟩", "|f⟩"]

    # .ravel(): save_all() returns (N, 1) columns, and the centres below are 1-D.
    all_I = np.concatenate([np.asarray(node.results[f"I_{ci}"]).ravel() for ci in range(N_CASES)])
    all_Q = np.concatenate([np.asarray(node.results[f"Q_{ci}"]).ravel() for ci in range(N_CASES)])
    # Pad the limits so the stored centres are always visible — if they fall far
    # outside the data cloud, that mismatch is the thing you need to see.
    all_I = np.concatenate([all_I, gef_centers[:, 0]])
    all_Q = np.concatenate([all_Q, gef_centers[:, 1]])
    pad_I = 0.08 * (all_I.max() - all_I.min())
    pad_Q = 0.08 * (all_Q.max() - all_Q.min())
    xlim = (all_I.min() - pad_I, all_I.max() + pad_I)
    ylim = (all_Q.min() - pad_Q, all_Q.max() + pad_Q)

    # ── Decision map: the exact rule readout_state_gef() applies in QUA ────────
    # L1 (Manhattan) nearest centre over gef_centers, evaluated on a grid.
    grid_I = np.linspace(xlim[0], xlim[1], 400)
    grid_Q = np.linspace(ylim[0], ylim[1], 400)
    GI, GQ = np.meshgrid(grid_I, grid_Q)
    decision = np.argmin(
        np.stack(
            [np.abs(GI - cx) + np.abs(GQ - cy) for cx, cy in gef_centers], axis=-1
        ),
        axis=-1,
    )
    region_cmap = ListedColormap(state_colors)

    for ci, (label, ax) in enumerate(zip(CASE_LABELS, axes.flatten())):
        I_arr = np.asarray(node.results[f"I_{ci}"])
        Q_arr = np.asarray(node.results[f"Q_{ci}"])

        ax.imshow(
            decision,
            origin="lower",
            extent=[xlim[0], xlim[1], ylim[0], ylim[1]],
            cmap=region_cmap, vmin=0, vmax=2,
            alpha=0.13, aspect="auto", zorder=0, interpolation="nearest",
        )

        ax.scatter(I_arr, Q_arr, s=3, alpha=0.15, color="#1a1a3e", zorder=3)
        for k, (cx, cy) in enumerate(gef_centers):
            ax.plot(cx, cy, marker="*", markersize=20, color=state_colors[k],
                    markeredgecolor="white", markeredgewidth=0.8, zorder=10,
                    label=state_names[k])

        cls = summary[label]
        info = f"P(g)={cls['P_g']*100:.1f}%  P(e)={cls['P_e']*100:.1f}%  P(f)={cls['P_f']*100:.1f}%"
        ax.set_title(f"{label}\n{info}", fontsize=9, fontweight="bold")
        # Raw demod units, not volts — same units as gef_centers, which node 15
        # stores via gef_centers_in_raw_adc() (V * readout.length / 2**12).
        ax.set_xlabel("I quadrature [raw demod]", fontsize=8)
        ax.set_ylabel("Q quadrature [raw demod]", fontsize=8)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)

        legend = ax.legend(loc="lower left", fontsize=8, markerscale=0.75,
                           title="Regions & Centers", title_fontsize=8,
                           framealpha=0.85)
        legend._legend_box.align = "left"

    plt.tight_layout()
    plt.show()

    # ── Bar chart: P(g/e/f) for each case ─────────────────────────────────
    fig_bar, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(N_CASES)
    w = 0.28
    pg_vals = [summary[l]["P_g"] * 100 for l in CASE_LABELS]
    pe_vals = [summary[l]["P_e"] * 100 for l in CASE_LABELS]
    pf_vals = [summary[l]["P_f"] * 100 for l in CASE_LABELS]

    ax.bar(x - w, pg_vals, w, label="P(g)", color="#4586E6")
    ax.bar(x,     pe_vals, w, label="P(e)", color="#FFA600")
    ax.bar(x + w, pf_vals, w, label="P(f)", color="#51A351")
    ax.set_xticks(x)
    ax.set_xticklabels(CASE_LABELS, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Population (%)")
    ax.set_title("GEF Active Reset Test — state populations", fontweight="bold")
    ax.legend()
    ax.set_ylim(0, 105)
    plt.tight_layout()
    plt.show()

    node.results["figures"] = {"iq_scatter": fig_iq, "bar_chart": fig_bar}


# %% {Save results}
@node.run_action()
def save_results(node: QualibrationNode[Parameters, Quam]):
    node.save()
