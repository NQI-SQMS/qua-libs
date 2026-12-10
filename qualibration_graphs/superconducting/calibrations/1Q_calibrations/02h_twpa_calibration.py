"""Jeongwon Kim, Akiva, Omrie, Wei  IQCC, 250924
Sweep pump frequency and amplitude
For each pumping point, calculate Gain, SNR improvement.
Currently optimized pumping point is maximum SNR improvement point(will be upgraded soon)

Prerequisites:
    - Need to the in which frequency dispersive feature of TWPA RPM resonator appears
    - Having calibrated the resonator frequency (nodes 02a, 02b and/or 02c).

* Gain is defined as the increase in the signal level.
    - twpa pump off : measure the signal response within  a 4MHz around the readout resonator
      singal_off= signal[dB]
    - twpa pump on :  measure signal response within the same 4MHz around the readout resonator
      singal_on= signal[dB]
    => gain=signal_on-signal_off
* SNR improvement is defined using OPX1000 as Spectrum Analyzer.
    - twpa pump off : measure within a 4 MHz window around the readout resonator twice
      measure(amp=0) for noise level
      measure(amp=from state file) for signal level
      snr_off= signal[dB]-noise[dB]
    - twpa pump on :  measure within a 4 MHz window around the readout resonator twice
      measure(amp=0) for noise level
      measure(amp=from state file) for signal level
    => dsnr=snr_on-snr_off
* pump_ : need to use non sticky pump(pump_) for twpa calibration
  pump  : sticky pump is for general twpa usage not for calibration

"""

# %% {Imports}
from qualibrate import QualibrationNode, NodeParameters
from quam_config import Quam
from qualibration_libs.data import convert_IQ_to_V

# from iqcc_calibration_tools.storage.save_utils import fetch_results_as_xarray
from qualang_tools.results import progress_counter
from qualibration_libs.data import XarrayDataFetcher
from calibration_utils.twpa_calibration.twpa_tools import *
from qualang_tools.results import fetching_tool
from qualang_tools.loops import from_array
from qualang_tools.multi_user import qm_session
from qualang_tools.units import unit
from qm import SimulationConfig
from qm.qua import *
from typing import Literal, Optional, List
from quam_builder.tools import calculate_voltage_scaling_factor
import matplotlib.pyplot as plt
import numpy as np
import math
import requests


def opxoutput(full_scale_power_dbm, amp):
    """Output power in dBm for a given full_scale_power_dbm/amplitude (base pulse
    amplitude = 1.0). Matches quam_builder.tools.power_tools.get_output_power_mw_channel
    (dBm = full_scale_power_dbm + 20*log10(amp)) -- the standard convention already
    used elsewhere in this codebase (e.g. the populate-state notebook cell)."""
    return full_scale_power_dbm + 20 * np.log10(amp)


# %% {Node_parameters}
class Parameters(NodeParameters):
    twpa: str = "twpa1"
    # qubits: Optional[List[str]] = None
    num_shots: int = 30
    pump_power_min_dbm: float = -42.0  # raw output power at the pump port, not an amplitude_scale
    pump_power_max_dbm: float = -30.0
    points: int = 10
    frequency_span_in_mhz: float = 4
    frequency_step_in_mhz: float = 0.5
    p_frequency_span_in_mhz: float = 60
    p_frequency_step_in_mhz: float = 10.0
    min_gain_db: float = 10.0  # gain floor the optimizer requires; lower this if your
    # TWPA's observed gain never reaches 10 dB, otherwise every point gets masked out.
    flux_point_joint_or_independent: Literal["joint", "independent"] = "joint"
    simulate: bool = False
    simulation_duration_ns: int = 4000
    timeout: int = 300
    load_data_id: Optional[int] = None


node = QualibrationNode[Parameters, Quam](name="02h_twpa_calibration", parameters=Parameters())


# node.results["date"] = {"date": node.date_time}
# %% {Initialize_QuAM_and_QOP}
# Class containing tools to help handling units and conversions.
u = unit(coerce_to_integer=True)
# Instantiate the QuAM class from the state file
machine = Quam.load()

# test parameter
# node.parameters.simulate = True
# node.parameters.simulation_duration_ns = 10_000
#

# Get the relevant QuAM components
assert node.parameters.twpa in machine.twpas, f'TWPA "{node.parameters.twpa}" not found in the QuAM.'
twpa = machine.twpas[node.parameters.twpa]
# twpa.qubits holds qubit names (e.g. "q1"), not qubit objects -- resolve them here.
qubits = [machine.qubits[q] if isinstance(q, str) else q for q in twpa.qubits]
resonators = [qubit.resonator for qubit in qubits]
# Generate the OPX and Octave configurations
config = machine.generate_config()
# Open Communication with the QOP
if node.parameters.load_data_id is None:
    qmm = machine.connect()
# %% # readout pulse information
readout_power = [
    np.round(
        opxoutput(
            qubits[i].resonator.opx_output.full_scale_power_dbm, qubits[i].resonator.operations["readout"].amplitude
        ),
        2,
    )
    for i in range(len(qubits))
]
readout_length = [qubits[i].resonator.operations["readout"].length for i in range(len(qubits))]
for i in range(len(readout_power)):
    print(
        f"{qubits[i].name}: readout power @ resonator={readout_power[i]}dBm, readout length={readout_length[i]}, Aro={qubits[i].resonator.operations['readout'].amplitude} "
    )
# %% {QUA_program}
n_avg = node.parameters.num_shots
# The frequency sweep around the resonator resonance frequency
span = node.parameters.frequency_span_in_mhz * u.MHz
step = node.parameters.frequency_step_in_mhz * u.MHz
dfs = np.arange(-span / 2, +span / 2, step)
# pump amp, frequency sweep
full_scale_power_dbm = twpa.pump.opx_output.full_scale_power_dbm
# Power sweep is specified directly in dBm of raw output power; convert to the
# absolute amplitude_scale this channel's full_scale_power_dbm actually needs.
amp_max = calculate_voltage_scaling_factor(full_scale_power_dbm, node.parameters.pump_power_max_dbm)
amp_min = calculate_voltage_scaling_factor(full_scale_power_dbm, node.parameters.pump_power_min_dbm)
amp_step = int((opxoutput(full_scale_power_dbm, amp_max) - (opxoutput(full_scale_power_dbm, amp_min))) / 0.2)
daps = np.logspace(np.log10(amp_min), np.log10(amp_max), node.parameters.points)
print(
    f"Sweeping pump power {node.parameters.pump_power_min_dbm} to "
    f"{node.parameters.pump_power_max_dbm} dBm -> amplitude_scale {amp_min:.4f} to "
    f"{amp_max:.4f} (full_scale_power_dbm={full_scale_power_dbm})"
)

span_p = node.parameters.p_frequency_span_in_mhz * u.MHz
step_p = node.parameters.p_frequency_step_in_mhz * u.MHz
dfps = np.arange(-span_p / 2, +span_p / 2, step_p)
pump_duration = (
    10 * len(dfs) * (qubits[0].resonator.operations["readout"].length + qubits[0].resonator.depletion_time)
) / 4  # (n_avg*len(dfs)*(qubits[0].resonator.operations["readout"].length+qubits[0].resonator.depletion_time))/4
with program() as twpa_pump_off:
    I, I_st, Q, Q_st, n, n_st = machine.declare_qua_variables()
    I_, I_st_, Q_, Q_st_, n_, n_st_ = machine.declare_qua_variables()
    dp = declare(int)  # QUA variable for the pump frequency
    da = declare(float)  # QUA variable for the pump amplitude
    df = declare(int)  # QUA variable for the readout frequency
    if hasattr(machine, "set_all_fluxes"):
        # Only relevant for flux-tunable qubits; this lab's fixed-frequency
        # transmon has no flux line, so Quam has no such method.
        for qubit in qubits:
            machine.set_all_fluxes(flux_point="joint", target=qubit)
    # TWPA off
    # The sticky `pump` element shares OPX output port 5 with the non-sticky `pump_`
    # used below, and holds whatever level it was last left at (e.g. by
    # initialize_qpu() when twpa.initialization is True, or by twpa_manual_tune).
    # Zero it explicitly so "pump off" really is pump off.
    ramp_to_zero(twpa.pump.name)
    with for_(n, 0, n < n_avg, n + 1):
        save(n, n_st)
        with for_(*from_array(dp, dfps)):
            with for_each_(da, daps):
                # measure readout responses around readout resonators without pump
                with for_(*from_array(df, dfs)):
                    for i, rr in enumerate(resonators):
                        # Update the resonator frequencies for all resonators
                        update_frequency(rr.name, df + rr.intermediate_frequency)
                        # Measure the resonator
                        rr.measure("readout", amplitude_scale=0, qua_vars=(I[i], Q[i]))
                        # wait for the resonator to relax
                        rr.wait(rr.depletion_time * u.ns)
                        # save data
                        save(I[i], I_st[i])
                        save(Q[i], Q_st[i])
                # align() why it doesnt work if i add this 10.12
                with for_(*from_array(df, dfs)):
                    for i, rr in enumerate(resonators):
                        # Update the resonator frequencies for all resonators
                        update_frequency(rr.name, df + rr.intermediate_frequency)
                        # Measure the resonator
                        rr.measure("readout", qua_vars=(I_[i], Q_[i]))
                        # wait for the resonator to relax
                        rr.wait(rr.depletion_time * u.ns)
                        # save data
                        save(I_[i], I_st_[i])
                        save(Q_[i], Q_st_[i])
                align()
    with stream_processing():
        n_st.save("n")
        for i in range(len(qubits)):
            I_st[i].buffer(len(dfs)).buffer(len(daps)).buffer(len(dfps)).average().save(f"I{i + 1}")
            Q_st[i].buffer(len(dfs)).buffer(len(daps)).buffer(len(dfps)).average().save(f"Q{i + 1}")
            I_st_[i].buffer(len(dfs)).buffer(len(daps)).buffer(len(dfps)).average().save(f"I_{i + 1}")
            Q_st_[i].buffer(len(dfs)).buffer(len(daps)).buffer(len(dfps)).average().save(f"Q_{i + 1}")
# ### TWPA on
with program() as twpa_pump_on:
    I, I_st, Q, Q_st, n, n_st = machine.declare_qua_variables()
    I_, I_st_, Q_, Q_st_, n_, n_st_ = machine.declare_qua_variables()
    dp = declare(int)  # QUA variable for the pump frequency
    da = declare(float)  # QUA variable for the pump amplitude
    df = declare(int)  # QUA variable for the readout frequency
    if hasattr(machine, "set_all_fluxes"):
        for qubit in qubits:
            machine.set_all_fluxes(flux_point="joint", target=qubit)
    # Zero the sticky `pump` element: it shares port 5 with `pump_`, so any level it
    # still holds would add an uncontrolled offset on top of the swept pump power.
    ramp_to_zero(twpa.pump.name)
    with for_(n, 0, n < n_avg, n + 1):
        save(n, n_st)
        with for_(*from_array(dp, dfps)):
            # Use the NON-STICKY pump element (`pump_`), per this node's docstring.
            # The sticky `pump` element holds its level between pulses and each new
            # play ADDS to it, so sweeping amplitude_scale on it accumulates across
            # every iteration and rails the pump almost immediately -- the swept
            # power axis then means nothing.
            update_frequency(twpa.pump_.name, dp + twpa.pump_.intermediate_frequency)
            with for_each_(da, daps):
                twpa.pump_.play("pump", amplitude_scale=da, duration=pump_duration)
                wait(250)  # 1000/4 wait 1us for pump to settle before readout
                # measure readout responses around readout resonators with pump
                with for_(*from_array(df, dfs)):
                    for i, rr in enumerate(resonators):
                        # Update the resonator frequencies for all resonators
                        update_frequency(rr.name, df + rr.intermediate_frequency)
                        # Measure the resonator, amp=0 -> see the noise level
                        rr.measure("readout", amplitude_scale=0, qua_vars=(I[i], Q[i]))
                        # wait for the resonator to relax
                        rr.wait(rr.depletion_time * u.ns)
                        # save data
                        save(I[i], I_st[i])
                        save(Q[i], Q_st[i])
                with for_(*from_array(df, dfs)):
                    for i, rr in enumerate(resonators):
                        # Update the resonator frequencies for all resonators
                        update_frequency(rr.name, df + rr.intermediate_frequency)
                        # Measure the resonator, amp, see the signal level
                        rr.measure("readout", qua_vars=(I_[i], Q_[i]))
                        # wait for the resonator to relax
                        rr.wait(rr.depletion_time * u.ns)
                        # save data
                        save(I_[i], I_st_[i])
                        save(Q_[i], Q_st_[i])
                align()
    with stream_processing():
        n_st.save("n")
        for i in range(len(qubits)):
            I_st[i].buffer(len(dfs)).buffer(len(daps)).buffer(len(dfps)).average().save(f"I{i + 1}")
            Q_st[i].buffer(len(dfs)).buffer(len(daps)).buffer(len(dfps)).average().save(f"Q{i + 1}")
            I_st_[i].buffer(len(dfs)).buffer(len(daps)).buffer(len(dfps)).average().save(f"I_{i + 1}")
            Q_st_[i].buffer(len(dfs)).buffer(len(daps)).buffer(len(dfps)).average().save(f"Q_{i + 1}")
# %% {Simulate_or_execute}
# requests.get('http://10.2.1.5/PWD=1234;' +':PWR:RF:OFF')
if node.parameters.simulate:
    # Simulates the QUA program for the specified duration
    simulation_config = SimulationConfig(duration=node.parameters.simulation_duration_ns * 4)  # In clock cycles = 4ns
    job = qmm.simulate(config, twpa_pump_off, simulation_config)

    # Get the simulated samples and plot them for all controllers
    samples = job.get_simulated_samples()
    fig, ax = plt.subplots(nrows=len(samples.keys()), sharex=True)
    for i, con in enumerate(samples.keys()):
        plt.subplot(len(samples.keys()), 1, i + 1)
        samples[con].plot()
        plt.title(f"{con}-Pump, Readout pulse simulation")
    plt.tight_layout()
    # Save the figure
    node.results = {"figure": plt.gcf()}
    node.save()
elif node.parameters.load_data_id is None:
    import xarray as xr

    node.namespace["sweep_axes"] = {
        "qubit": xr.DataArray([q.name for q in qubits]),
        "pump_freq": xr.DataArray(dfps),
        "pump_amp": xr.DataArray(daps),
        "freq": xr.DataArray(dfs),
    }

    # NOTE: this first execution is the PUMP-OFF reference. It previously ran
    # `twpa_pump_on` by mistake, which made Gain/dSNR a difference between two
    # identical pump-on measurements -- i.e. pure run-to-run noise centred on zero.
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        job = qm.execute(twpa_pump_off)
        data_fetcher = XarrayDataFetcher(job, node.namespace["sweep_axes"])
        for dataset in data_fetcher:
            progress_counter(
                data_fetcher.get("n", 0),
                node.parameters.num_shots,
                start_time=data_fetcher.t_start,
            )
        # Display the execution report to expose possible runtime errors
        node.log(job.execution_report())
    # Register the raw dataset
    ds = dataset

    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        job_ = qm.execute(twpa_pump_on)
        data_fetcher_ = XarrayDataFetcher(job_, node.namespace["sweep_axes"])
        for dataset_ in data_fetcher_:
            progress_counter(
                data_fetcher_.get("n", 0),
                node.parameters.num_shots,
                start_time=data_fetcher_.t_start,
            )
        # Display the execution report to expose possible runtime errors
        node.log(job_.execution_report())
    # Register the raw dataset
    ds_ = dataset_
# %% {Data_fetching_and_dataset_creation}
# data for pump off
ds = convert_IQ_to_V(ds, qubits)
# Derive the amplitude IQ_abs = sqrt(I**2 + Q**2)
ds = ds.assign({"IQ_abs_noise": 1e3 * np.sqrt(ds["I"] ** 2 + ds["Q"] ** 2)})
ds = ds.assign({"IQ_abs_signal": 1e3 * np.sqrt(ds["I_"] ** 2 + ds["Q_"] ** 2)})
pumpoff_snr = snr(ds, qubits, dfps, daps)

# data for pump on
ds_ = convert_IQ_to_V(ds_, qubits)
# Derive the amplitude IQ_abs = sqrt(I**2 + Q**2)
ds_ = ds_.assign({"IQ_abs_noise": 1e3 * np.sqrt(ds_["I"] ** 2 + ds_["Q"] ** 2)})  # mV
ds_ = ds_.assign({"IQ_abs_signal": 1e3 * np.sqrt(ds_["I_"] ** 2 + ds_["Q_"] ** 2)})  # mV
pumpon_snr = snr(ds_, qubits, dfps, daps)
# %% {Data Analysis}
# SNR improvement & Gain
RF_freq = np.array([dfs + q.resonator.RF_frequency for q in qubits])
dsnr = pumpon_snr - pumpoff_snr
Gain = gain(ds, ds_, qubits, dfps, daps)
linear_gain = 10 ** (Gain / 20)
linear_dsnr = 10 ** (dsnr / 20)
node.results = {"snr_improvement": dsnr, "gain": Gain}
p_lo = twpa.pump.LO_frequency
p_if = twpa.pump.intermediate_frequency
# pump at max avg_gain
pumpATmaxG = pump_maxgain(Gain, dfps, daps)
print(
    f"max Avg Gain({np.round(20 * np.log10(np.max(np.mean(linear_gain, axis=0))))}dB) at fp={np.round((p_lo + p_if + pumpATmaxG[0][0]) * 1e-9, 3)}GHz,Pp={np.round(opxoutput(full_scale_power_dbm, pumpATmaxG[0][1]), 2)},Pamp={np.round(pumpATmaxG[0][1], 3)}"
)
# pump at max dSNR
pumpATmaxDSNR = pump_maxdsnr(dsnr, dfps, daps)
maxDSNR_point = {
    "fp": np.round((p_lo + p_if + pumpATmaxDSNR[0][0]), 3),
    "Pp": opxoutput(full_scale_power_dbm, pumpATmaxDSNR[0][1]),
    "Pamp": np.round(pumpATmaxDSNR[0][1], 3),
}
node.results["maxDSNR point"] = maxDSNR_point
# %% {Plotting}
time_sec = (
    1e-9
    * 12
    * n_avg
    * len(daps)
    * len(dfps)
    * len(dfs)
    * (qubits[0].resonator.operations["readout"].length + qubits[0].resonator.depletion_time)
)
print(f"calibration time = {np.round(time_sec, 3)} sec")
## SIGNAL S21 PLOT
ncols = 2
nrows = math.ceil(len(qubits) / ncols)
fig, axes = plt.subplots(nrows, ncols, figsize=(6, 8))
axes = axes.flatten()
for i, ax in enumerate(axes):
    if i < len(qubits):  # only plot existing qubits
        ax.plot(
            RF_freq[i] * 1e-9, ds.IQ_abs_signal.values[i][0][0], label="pumpoff", color="black"
        )  # [0][0] arbitrary n_avg number of averaged S21 data
        ax.plot(
            RF_freq[i] * 1e-9,
            ds_.IQ_abs_signal.values[i][pumpATmaxG[1][0]][pumpATmaxG[1][1]],
            label="pump @ maxG",
            color="red",
        )
        ax.plot(
            RF_freq[i] * 1e-9,
            ds_.IQ_abs_signal.values[i][pumpATmaxDSNR[1][0]][pumpATmaxDSNR[1][1]],
            label="pump @ maxDsnr",
            color="blue",
        )
        ax.set_title(f"{qubits[i].name} Signal S21", fontsize=14)
        ax.set_xlabel("Res.freq [GHz]", fontsize=12)
        ax.set_ylabel("Trans.amp. [mV]", fontsize=12)
        ax.legend(fontsize=4, loc="upper right")
    else:
        ax.axis("off")
plt.tight_layout()
s = plt.gcf()
plt.show()
## Noise PLOT
fig, axes = plt.subplots(nrows, ncols, figsize=(6, 8))
axes = axes.flatten()
for i, ax in enumerate(axes):
    if i < len(qubits):  # only plot existing qubits
        ax.plot(
            RF_freq[i] * 1e-9, ds.IQ_abs_noise.values[i][0][0], label="pumpoff", color="black"
        )  # [0][0] arbitrary n_avg number of averaged S21 data
        ax.plot(
            RF_freq[i] * 1e-9,
            ds_.IQ_abs_noise.values[i][pumpATmaxG[1][0]][pumpATmaxG[1][1]],
            label="pump @ maxG",
            color="red",
        )
        ax.plot(
            RF_freq[i] * 1e-9,
            ds_.IQ_abs_noise.values[i][pumpATmaxDSNR[1][0]][pumpATmaxDSNR[1][1]],
            label="pump @ maxDsnr",
            color="blue",
        )
        ax.set_title(f"{qubits[i].name}, Noise", fontsize=14)
        ax.set_xlabel("Res.freq [GHz]", fontsize=12)
        ax.set_ylabel("Trans.amp. [mV]", fontsize=12)
        ax.set_ylim(0, max(ds_.IQ_abs_signal.values[i][pumpATmaxG[1][0]][pumpATmaxG[1][1]]))
        ax.legend(fontsize=4, loc="upper right")
    else:
        ax.axis("off")
plt.tight_layout()
n = plt.gcf()
plt.show()
##
pump_frequency = twpa.pump.LO_frequency + twpa.pump.intermediate_frequency + dfps
pump_power = opxoutput(full_scale_power_dbm, daps)
pump_power[np.isneginf(pump_power)] = 0
indices = np.linspace(0, len(pump_frequency) - 1, 10, dtype=int)
selected_frequencies = np.round(pump_frequency[indices] * 1e-9, 3)
ytick_pos = np.linspace(0, len(dfps) - 1, len(selected_frequencies))
indices_ = np.linspace(0, len(pump_power) - 1, 10, dtype=int)
selected_powers = np.round(pump_power[indices_], 2)
xtick_pos = np.linspace(0, len(daps) - 1, len(selected_powers))
# -------------------------------------------------------
gain_avg = 20 * np.log10(np.mean(linear_gain, axis=0))
dsnr_avg = 20 * np.log10(np.mean(linear_dsnr, axis=0))
fig, axs = plt.subplots(1, 3, figsize=(12, 5))
cmap = plt.cm.viridis.copy()
cmap.set_under("gray")
# plot gain vs pump
im0 = axs[0].imshow(
    gain_avg, origin="lower", aspect="auto", extent=[0, len(daps) - 1, 0, len(dfps) - 1], cmap=cmap, vmin=0
)
axs[0].set_xticks(xtick_pos)
axs[0].set_xticklabels(selected_powers, rotation=90)
axs[0].set_yticks(ytick_pos)
axs[0].set_yticklabels(selected_frequencies)
axs[0].set_title(f"{twpa.id} pump vs Gain", fontsize=15)
axs[0].set_xlabel("pump power[dBm]", fontsize=20)
axs[0].set_ylabel("pump frequency[GHz]", fontsize=20)
cbar0 = fig.colorbar(im0, ax=axs[0])
cbar0.set_label("Avg Gain [dB]", fontsize=14)
print(
    f"max Avg dSNR({np.round(20 * np.log10(np.max(np.mean(linear_dsnr, axis=0))), 2)}dB) \n at fp={np.round((p_lo + p_if + pumpATmaxDSNR[0][0]) * 1e-9, 3)}GHz,Pp={np.round(opxoutput(full_scale_power_dbm, pumpATmaxDSNR[0][1]), 2)},Pamp={np.round(pumpATmaxDSNR[0][1], 3)} \n {len(dfs)}*{len(daps)}*{len(dfps)}*{n_avg}"
)

# plot dSNR vs pump

im1 = axs[1].imshow(
    dsnr_avg, origin="lower", aspect="auto", extent=[0, len(daps) - 1, 0, len(dfps) - 1], cmap=cmap, vmin=0
)
axs[1].set_xticks(xtick_pos)
axs[1].set_xticklabels(selected_powers, rotation=90)
axs[1].set_yticks(ytick_pos)
axs[1].set_yticklabels(selected_frequencies)
axs[1].set_title(f"{twpa.id} pump vs dSNR ", fontsize=15)
axs[1].set_xlabel("pump amplitude", fontsize=20)
axs[1].set_ylabel("pump frequency[GHz]", fontsize=20)
cbar1 = fig.colorbar(im1, ax=axs[1])
cbar1.set_label("Avg dSNR [dB]", fontsize=14)

# plot gain, dsnr : TWPA SPEC
axs[2].scatter(gain_avg, dsnr_avg, s=4)
axs[2].set_title("pump vs gain,dsnr", fontsize=20)
axs[2].set_xlabel("Gain Average", fontsize=20)
axs[2].set_ylabel("dSNR Average", fontsize=20)
axs[2].set_xlim(0, np.max(gain_avg) + 1)
axs[2].set_ylim(0, np.max(dsnr_avg) + 1)
plt.tight_layout()
map = plt.gcf()
plt.show()

# operation window
plt.plot(figzise=(4, 3))
mingain = node.parameters.min_gain_db  # min_gain(qubits, twpas)
mindsnr = min_dsnr(qubits, dsnr_avg, 2.5, 0.95, dfps, daps)
optimized_pump = optimizer(mingain, mindsnr, gain_avg, dsnr_avg, daps, dfps, p_lo, p_if)
plt.scatter(gain_avg, dsnr_avg, s=4)
plt.scatter(gain_avg[optimized_pump], dsnr_avg[optimized_pump], s=10, color="red")
plt.axhline(y=mindsnr, color="red", linestyle="--", linewidth=1)
plt.axvline(x=mingain, color="red", linestyle="--", linewidth=1)
plt.title(f"{twpa.id} operation window", fontsize=20)
plt.xlabel("Average Gain", fontsize=20)
plt.ylabel("Average dSNR", fontsize=20)
plt.xlim(0, np.max(gain_avg) + 1)
plt.ylim(0, np.max(dsnr_avg) + 1)
plt.tight_layout()
window = plt.gcf()
plt.show()
# %% {Update_state}
operation_point = {
    "fp": np.round((p_lo + p_if + dfps[optimized_pump[0]]), 3),
    "Pp": opxoutput(full_scale_power_dbm, daps[optimized_pump[1]]),
    "Pamp": np.round(daps[optimized_pump[1]], 3),
}
node.results["operation point"] = operation_point
node.results["Ps"] = {"Ps": readout_power}
node.results["figures"] = {"signal": s, "noise": n, "map": map, "operation_window": window}
if not node.parameters.load_data_id:
    with node.record_state_updates():
        # dfps holds relative detunings, not absolute frequencies (see maxDSNR_point
        # above) -- pump_frequency must be stored as an absolute frequency.
        twpa.pump_frequency = p_lo + p_if + dfps[optimized_pump[0]]
        twpa.pump_amplitude = daps[optimized_pump[1]]
        twpa.max_avg_gain = np.round(np.max(np.mean(Gain, axis=0)))
        twpa.max_avg_snr_improvement = np.round(np.max(np.mean(dsnr, axis=0)))

    # %% {Save_results}
    node.outcomes = {q.name: "successful" for q in qubits}
    node.results["initial_parameters"] = node.parameters.model_dump()
    node.machine = machine
    node.save()
# %%
