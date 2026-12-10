from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from model import *
import pandas as pd
import os
from pathlib import Path
from scipy.integrate import solve_ivp
BASE=Path(__file__).resolve().parents[1]
os.chdir(BASE/'figures')
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'figure.titlesize':12})
def display(obj):
    print(getattr(obj,'data',obj).to_string() if hasattr(getattr(obj,'data',obj),'to_string') else obj)
def setup(names):
    names=iter(names)
    def save():
        fig=plt.gcf()
        fig.savefig(next(names)+'.png',dpi=180,bbox_inches='tight',facecolor='white')
        plt.close(fig)
    plt.show=save

setup(['Q6-steps', 'Q6-fit'])
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp


# Nominal operating point
initial_state = np.asarray(x0, dtype=float)
volume_sp = 1000.0
temperature_sp = float(initial_state[5])
product_nominal = float(initial_state[2])

inlet_flow_nominal = 51.0
outlet_flow_nominal = 51.0
coolant_flow_nominal = 18.0
feed_temperature_nominal = 25.0
feed_glucose_nominal = 60.0

# Existing volume controller, FC, from Q4
volume_kc = -0.25
volume_ti = 16.0

# Existing temperature controller, TC, from Q5
temperature_tau = 28.66
temperature_process_gain = -0.2014
temperature_lambda = 9.0
temperature_kc = temperature_tau / (
    temperature_process_gain * (temperature_lambda + T_DELAY)
)

sample_interval = 1.0
delay_samples = int(round(T_DELAY / sample_interval))
step_time = 20.0
final_time = 400.0

time = np.arange(0.0, final_time + sample_interval, sample_interval)
measurement_indices = np.maximum(np.arange(time.size) - delay_samples, 0)
after_step = time >= step_time


def simulate_product_step(*, inlet_flow_step=0.0, feed_glucose_step=0.0):
    """Run a product identification test with FC and TC active."""
    states = np.empty((initial_state.size, time.size))
    states[:, 0] = initial_state

    inlet_flow = inlet_flow_nominal + inlet_flow_step * after_step
    feed_glucose = feed_glucose_nominal + feed_glucose_step * after_step

    volume_integral = 0.0
    temperature_integral = 0.0

    for k in range(time.size - 1):
        measured_index = measurement_indices[k]

        # FC adjusts outlet flow to maintain 1000 L.
        volume_error = volume_sp - states[0, measured_index]
        outlet_command = outlet_flow_nominal + volume_kc * (
            volume_error + volume_integral / volume_ti
        )

        # TC adjusts jacket coolant flow to maintain nominal reactor temperature.
        temperature_error = temperature_sp - states[5, measured_index]
        requested_coolant = coolant_flow_nominal + temperature_kc * (
            temperature_error + temperature_integral / temperature_tau
        )
        coolant_command = max(0.0, requested_coolant)

        # Advance the supplied seven-state reactor model one sample.
        solution = solve_ivp(
            model,
            (time[k], time[k + 1]),
            states[:, k],
            args=(
                lambda t: inlet_flow[k],
                lambda t: outlet_command,
                lambda t: feed_temperature_nominal,
                lambda t: feed_glucose[k],
                lambda t: coolant_command,
            ),
            method="BDF",
            t_eval=[time[k + 1]],
            rtol=1e-7,
            atol=1e-9,
        )
        if not solution.success:
            raise RuntimeError(solution.message)

        states[:, k + 1] = solution.y[:, -1]
        volume_integral += volume_error * sample_interval

        # Prevent integral buildup when coolant is at its zero-flow limit.
        if requested_coolant > 0.0 or temperature_error < 0.0:
            temperature_integral += temperature_error * sample_interval

    return {
        "states": states,
        "product_actual": states[2],
        "product_measured": states[2, measurement_indices],
    }


# Test 1 — Candidate manipulated-input path: Fi → Cp.
flow_run = simulate_product_step(inlet_flow_step=1.0)

# Test 2 — Disturbance path: Cs,in → Cp.
glucose_run = simulate_product_step(feed_glucose_step=1.0)

tests = [
    ("Inlet flow: 51 → 52", flow_run, 1.0, "(g/L) per flow unit"),
    ("Feed glucose: 60 → 61 g/L", glucose_run, 1.0, "(g/L)/(g/L)"),
]

rows = []
for name, run, step_size, gain_unit in tests:
    actual = run["product_actual"]
    change = actual[after_step] - product_nominal

    rows.append({
        "Step test": name,
        "Initial Cp (g/L)": product_nominal,
        "Final Cp (g/L)": actual[-1],
        "Minimum ΔCp (g/L)": change.min(),
        "Maximum ΔCp (g/L)": change.max(),
        "Steady-state gain": (actual[-1] - product_nominal) / step_size,
        "Gain unit": gain_unit,
    })

results = pd.DataFrame(rows).set_index("Step test")
display(results)


# Plot the two responses separately, with their own y-axis scales.
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)

for ax, (name, run, _, _) in zip(axes, tests):
    ax.plot(
        time, run["product_actual"] - product_nominal,
        label="Actual ethanol deviation",
    )
    ax.plot(
        time, run["product_measured"] - product_nominal,
        "--", label="Measured ethanol deviation",
    )
    ax.axhline(0.0, color="0.5", linewidth=1)
    ax.axvline(step_time, color="0.5", linestyle=":", label="Input step")
    ax.set(
        title=name,
        xlabel="Time (model units)",
        ylabel="Ethanol deviation, ΔCp (g/L)",
        xlim=(0, 220),
    )
    ax.grid(alpha=0.25)
    ax.legend()

fig.suptitle("Q6(a) — Ethanol step responses with FC and TC active")
plt.show()

from scipy.optimize import least_squares
from scipy.signal import TransferFunction, step

# Use the inlet-flow test. Reset elapsed time to zero at the step.
t_fit = time[after_step] - step_time
cp_fit_data = flow_run["product_actual"][after_step] - product_nominal

flow_step_size = 1.0  # 51 → 52
K = cp_fit_data[-1] / flow_step_size

def predicted_step(params):
    tau_1, tau_2, tau_z = params

    # (1 + tau_1*s)(1 + tau_2*s)
    denominator = [tau_1 * tau_2, tau_1 + tau_2, 1.0]
    numerator = [-K * tau_z, K]

    plant = TransferFunction(numerator, denominator)
    _, unit_step_response = step(plant, T=t_fit)
    return flow_step_size * unit_step_response

fits = []
for guess in ([10, 40, 15], [20, 20, 40], [2, 60, 8]):
    fit = least_squares(
        lambda params: predicted_step(params) - cp_fit_data,
        x0=guess,
        bounds=([0.2, 0.2, 0.01], [500.0, 500.0, 500.0]),
    )
    if fit.success:
        fits.append(fit)

if not fits:
    raise RuntimeError("The Case K step-response fit did not converge.")

best_fit = min(fits, key=lambda result: result.cost)
tau_1, tau_2, tau_z = best_fit.x
rmse = np.sqrt(np.mean(best_fit.fun**2))

print(f"K = {K:.5f} (g/L) per flow unit")
print(f"tau_1 = {tau_1:.3f}, tau_2 = {tau_2:.3f}, tau_z = {tau_z:.3f}")
print(f"Fit RMSE = {rmse:.5f} g/L")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(t_fit, cp_fit_data, label="Nonlinear reactor")
ax.plot(t_fit, predicted_step(best_fit.x), "--", label="Case K fit")
ax.axhline(K * flow_step_size, color="0.5", linestyle=":", label="Final deviation")
ax.set(
    xlabel="Time since inlet-flow step (model units)",
    ylabel="Ethanol deviation (g/L)",
    xlim=(0, 180),
)
ax.legend()
plt.show()
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.integrate import solve_ivp, trapezoid


INITIAL = np.asarray(x0, dtype=float)
V_SP, CP_SP, T_SP = 1000.0, INITIAL[2], INITIAL[5]
F_IN, F_OUT, F_COOLANT = 51.0, 51.0, 18.0
T_FEED, CS_FEED = 25.0, 60.0
DT, START, END = 1.0, 20.0, 320.0
PERIOD = 30.0  # Figure 3, assuming one model time unit per minute
SMALL_STEP, LARGE_STEP = 0.10, 1.00
TEMPERATURE_TIMES = START + np.array([0.0, 20.0, 50.0, 70.0])
TEMPERATURE_VALUES = (25.0, 35.0, 35.0, 25.0)
TIME = np.arange(0.0, END + DT, DT)
DELAY_SAMPLES = int(round(T_DELAY / DT))
if not np.isclose(DELAY_SAMPLES * DT, T_DELAY):
    raise ValueError("Choose a sample interval that divides the measurement delay.")
DELAY_INDEX = np.maximum(np.arange(TIME.size) - DELAY_SAMPLES, 0)
AFTER_START = TIME >= START
LAST_TWO_CYCLES = TIME > END - 2.0 * PERIOD

FC_KC, FC_TI = -0.25, 16.0
TC_TI = 28.66
TC_KC = TC_TI / (-0.2014 * (9.0 + T_DELAY))

# Q6(b) — Case K IMC settings used as a PI approximation.
PROCESS_GAIN = -0.1371506575
TAU_1, TAU_2, TAU_ZERO = 6.12601487, 6.12601487, 9.08961595
LAMBDAS = (30.0, 45.0, 60.0)
SELECTED_LAMBDA = 45.0


def cc_gains(lam):
    scale = lam + TAU_ZERO + T_DELAY
    ti = TAU_1 + TAU_2 + TAU_ZERO * T_DELAY / scale
    kc = ti / (PROCESS_GAIN * scale)
    return kc, ti


def simulate(test, cc=None):
    """Advance the supplied nonlinear reactor model with sampled PI control."""
    states = np.empty((INITIAL.size, TIME.size))
    states[:, 0] = INITIAL
    inlet = np.empty(TIME.size - 1)
    sp = np.full(TIME.shape, CP_SP)
    feed_glucose = np.full(TIME.shape, CS_FEED)
    if test in ("small_sp", "large_sp"):
        step_size = SMALL_STEP if test == "small_sp" else LARGE_STEP
        sp[AFTER_START] += step_size
    if test in ("glucose", "both"):
        elapsed = TIME[AFTER_START] - START
        feed_glucose[AFTER_START] = 72.5 + 12.5 * np.cos(2 * np.pi * elapsed / PERIOD)

    def feed_temperature(t):
        if test in ("temperature", "both"):
            return float(np.interp(t, TEMPERATURE_TIMES, TEMPERATURE_VALUES))
        return T_FEED

    volume_integral = temperature_integral = concentration_integral = 0.0
    for k in range(TIME.size - 1):
        measured = states[:, DELAY_INDEX[k]]
        volume_error = V_SP - measured[0]
        temperature_error = T_SP - measured[5]
        concentration_error = sp[k] - measured[2]

        outlet_command = F_OUT + FC_KC * (volume_error + volume_integral / FC_TI)
        requested_coolant = F_COOLANT + TC_KC * (
            temperature_error + temperature_integral / TC_TI
        )
        coolant_command = max(0.0, requested_coolant)

        inlet_command = F_IN
        if cc is not None:
            kc, ti = cc
            requested_inlet = F_IN + kc * (concentration_error + concentration_integral / ti)
            inlet_command = max(0.0, requested_inlet)
            if requested_inlet > 0.0 or kc * concentration_error > 0.0:
                concentration_integral += concentration_error * DT
        inlet[k] = inlet_command

        solution = solve_ivp(
            model,
            (TIME[k], TIME[k + 1]),
            states[:, k],
            args=(
                lambda t: inlet_command,
                lambda t: outlet_command,
                feed_temperature,
                lambda t: feed_glucose[k],
                lambda t: coolant_command,
            ),
            method="BDF",
            t_eval=[TIME[k + 1]],
            rtol=1e-8,
            atol=1e-9,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        states[:, k + 1] = solution.y[:, -1]
        volume_integral += volume_error * DT
        if requested_coolant > 0.0 or TC_KC * temperature_error > 0.0:
            temperature_integral += temperature_error * DT

    return {
        "sp": sp,
        "pv": states[2, DELAY_INDEX],
        "mv": inlet,
    }


def finish_figure(fig, filename):
    fig.savefig(Path(filename), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def style_axis(ax, ylabel):
    ax.set(xlabel="Time (model units)", ylabel=ylabel)
    ax.grid(alpha=0.22)


tracking = {lam: simulate("small_sp", cc_gains(lam)) for lam in LAMBDAS}
disturbance = {lam: simulate("glucose", cc_gains(lam)) for lam in LAMBDAS}
baseline = simulate("glucose")

performance = []
for lam in LAMBDAS:
    kc, ti = cc_gains(lam)
    sp_error = tracking[lam]["pv"][AFTER_START] - tracking[lam]["sp"][AFTER_START]
    late_disturbance = disturbance[lam]["pv"][LAST_TWO_CYCLES] - CP_SP
    performance.append({
        "Lambda": lam,
        "CC gain": kc,
        "Integral time": ti,
        "Setpoint IAE": trapezoid(np.abs(sp_error), dx=DT),
        "Final SP tracking error (PV - SP)": sp_error[-1],
        "Mean disturbance error": late_disturbance.mean(),
        "Disturbance peak-to-peak": np.ptp(late_disturbance),
    })
display(pd.DataFrame(performance).set_index("Lambda").round(5))

fig, (ax_sp, ax_dist) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
for lam, color in zip(LAMBDAS, ("#a34d31", "#155b83", "#477759")):
    width = 2.6 if lam == SELECTED_LAMBDA else 1.4
    ax_sp.plot(TIME, tracking[lam]["pv"], color=color, lw=width, label=f"λ = {lam:g}")
    ax_dist.plot(TIME, disturbance[lam]["pv"], color=color, lw=width, label=f"λ = {lam:g}")
ax_sp.step(TIME, tracking[SELECTED_LAMBDA]["sp"], where="post", color="0.2", ls="--", label="SP")
ax_dist.axhline(CP_SP, color="0.2", ls="--", label="SP")
ax_dist.plot(TIME, baseline["pv"], color="0.48", ls=":", lw=1.6, label="CC off")
for ax, title in zip((ax_sp, ax_dist), ("+0.10 g/L setpoint step", "Figure 3 feed-glucose disturbance")):
    ax.set_title(title)
    ax.axvline(START, color="0.6", lw=0.8)
    style_axis(ax, "Measured ethanol (g/L)")
    ax.legend()
fig.suptitle("Q6(b) — Comparing CC tuning settings")
finish_figure(fig, "Q6b-CC-lambda-sweep.png")


# Q6(c) — The five experiments listed in the assignment.
cases = (
    ("i. Small ethanol SP step (+0.10 g/L)", tracking[SELECTED_LAMBDA]),
    ("ii. Large ethanol SP step (+1.00 g/L)", simulate("large_sp", cc_gains(SELECTED_LAMBDA))),
    ("iii. Figure 3 feed-glucose disturbance", disturbance[SELECTED_LAMBDA]),
    ("iv. Figure 2 feed-temperature disturbance", simulate("temperature", cc_gains(SELECTED_LAMBDA))),
    ("v. Simultaneous feed disturbances", simulate("both", cc_gains(SELECTED_LAMBDA))),
)

rows = []
for title, run in cases:
    error = run["pv"] - run["sp"]
    mv = run["mv"]
    rows.append({
        "Scenario": title,
        "Final SP": run["sp"][-1],
        "Final PV": run["pv"][-1],
        "Minimum PV - SP": error[AFTER_START].min(),
        "Maximum PV - SP": error[AFTER_START].max(),
        "Tail mean PV - SP": error[LAST_TWO_CYCLES].mean(),
        "Tail PV peak-to-peak": np.ptp(run["pv"][LAST_TWO_CYCLES]),
        "Minimum inlet flow": mv.min(),
        "Maximum inlet flow": mv.max(),
    })

results = pd.DataFrame(rows).set_index("Scenario")
display(results.round(4))
dist_on = disturbance[SELECTED_LAMBDA]["pv"][LAST_TWO_CYCLES] - CP_SP
dist_off = baseline["pv"][LAST_TWO_CYCLES] - CP_SP
print(f"Glucose test, mean PV error with CC off/on: {dist_off.mean():+.5f} / {dist_on.mean():+.5f} g/L")

fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
for ax, (title, run) in zip(axes.flat, cases):
    ax.step(TIME, run["sp"], where="post", color="0.25", ls="--", label="SP")
    ax.plot(TIME, run["pv"], color="#155b83", label="PV — measured ethanol")
    ax.axvline(START, color="0.6", lw=0.8)
    ax.set_title(title)
    style_axis(ax, "Ethanol concentration (g/L)")
axes[0, 0].legend()
axes[-1, -1].set_visible(False)
fig.suptitle("Q6(c) — Setpoint and process variable, λ = 45")
finish_figure(fig, "Q6c-five-scenarios-SP-PV.png")

fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained")
for ax, (title, run) in zip(axes.flat, cases):
    ax.stairs(run["mv"], TIME, baseline=None, color="#155b83", label="MV — inlet flow")
    ax.axhline(F_IN, color="0.25", ls="--", label="Nominal flow")
    ax.axvline(START, color="0.6", lw=0.8)
    ax.set_title(title)
    style_axis(ax, "Reactor inlet flow (model flow units)")
axes[0, 0].legend()
axes[-1, -1].set_visible(False)
fig.suptitle("Q6(c) — Manipulated variable, λ = 45")
finish_figure(fig, "Q6c-five-scenarios-MV.png")

