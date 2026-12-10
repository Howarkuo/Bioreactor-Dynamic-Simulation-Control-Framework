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

setup([])
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.integrate import solve_ivp, trapezoid
from scipy.optimize import least_squares
from scipy.signal import TransferFunction, step, tf2ss, cont2discrete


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

# Existing Q6 feedback controller, Case K IMC-tuned PI.
PROCESS_GAIN = -0.1371506575
TAU_1, TAU_2, TAU_ZERO = 6.12601487, 6.12601487, 9.08961595
SELECTED_LAMBDA = 45.0


def cc_gains(lam):
    scale = lam + TAU_ZERO + T_DELAY
    ti = TAU_1 + TAU_2 + TAU_ZERO * T_DELAY / scale
    kc = ti / (PROCESS_GAIN * scale)
    return kc, ti


def simulate(test, cc=None, ff=None, glucose_step=0.0):
    """Simulate the plant with FC and TC active; choose CC or FFC."""
    if cc is not None and ff is not None:
        raise ValueError("Choose CC or FFC for the individual-controller comparison.")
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

    if test == "identify":
        feed_glucose[AFTER_START] += glucose_step

    def feed_temperature(t):
        if test in ("temperature", "both"):
            return float(np.interp(t, TEMPERATURE_TIMES, TEMPERATURE_VALUES))
        return T_FEED

    volume_integral = temperature_integral = concentration_integral = 0.0
    if ff is not None:
        a, b, c, d = tf2ss(*ff)
        a, b, c, d, _ = cont2discrete((a, b, c, d), DT, method="zoh")
        ff_state = np.zeros(a.shape[0])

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
        if ff is not None:
            # Ideal disturbance transmitter, G_t = 1, no additional delay.
            # FFC uses ONLY the measured inlet glucose deviation.
            disturbance = feed_glucose[k] - CS_FEED
            ff_command = float((c @ ff_state + d[:, 0] * disturbance)[0])
            inlet_command = max(0.0, F_IN + ff_command)
            ff_state = a @ ff_state + b[:, 0] * disturbance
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
        "states": states,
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



# Q7(a) — Step-test identification with FC and TC active and CC/FFC off.
# Small step identifies local dynamics; full-range step checks model validity.
step_sizes = (1.0, 25.0)
fits = {}
fit_rows = []
t_fit = TIME[AFTER_START] - START
for size in step_sizes:
    run = simulate("identify", glucose_step=size)
    response = run["states"][2, AFTER_START] - CP_SP
    gain = response[-1] / size

    def predicted(params):
        tau, damping = params
        tf = TransferFunction([gain * size], [tau**2, 2 * damping * tau, 1])
        return step(tf, T=t_fit)[1]

    fitted = least_squares(lambda p: (predicted(p) - response) / abs(gain * size),
                           [13.0, 0.5], bounds=([0.01, 0.01], [500.0, 10.0]))
    if not fitted.success:
        raise RuntimeError(fitted.message)
    tau, damping = fitted.x
    model_curve = predicted(fitted.x)
    fits[size] = {"gain": gain, "tau": tau, "damping": damping,
                  "actual": response, "fit": model_curve}
    fit_rows.append({
        "Glucose step": size,
        "K_d": gain, "tau": tau, "zeta": damping,
        "Denominator s^2": tau**2, "Denominator s": 2*tau*damping,
        "RMSE (g/L)": np.sqrt(np.mean((model_curve-response)**2)),
        "Final concentration change (g/L)": response[-1],
    })
fit_table = pd.DataFrame(fit_rows).set_index("Glucose step")
display(fit_table.round(6))
print(fit_table.round(6).to_string())

fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for ax, size in zip(axes, step_sizes):
    fit = fits[size]
    ax.plot(t_fit, fit["actual"], label="Nonlinear reactor")
    ax.plot(t_fit, fit["fit"], "--", label="Second-order fit")
    ax.set(title=f"Glucose step: 60 → {60+size:g} g/L", xlim=(0, 180))
    style_axis(ax, "Actual ethanol deviation (g/L)")
    ax.set_xlabel("Time since glucose step")
    ax.legend()
fig.suptitle("Q7(a) — Disturbance identification before sensor delay")
finish_figure(fig, "Q7a-disturbance-identification.png")

# Q7(b) — Stable frequency-matched approximation for Figure 3.
# Exact FFC -G_d/G_p would invert the RHP zero (1 - TAU_ZERO*s).
# Use the full-range step fit for the 60–85 g/L operating range.
fit = fits[25.0]
kd, tau, zeta = fit["gain"], fit["tau"], fit["damping"]
omega = 2*np.pi/PERIOD
s = 1j*omega
gp_at_omega = PROCESS_GAIN*(1-TAU_ZERO*s)/((1+TAU_1*s)*(1+TAU_2*s))
gd_at_omega = kd/(tau**2*s**2+2*zeta*tau*s+1)
ideal_dc = -kd/PROCESS_GAIN
ideal_at_omega = -gd_at_omega/gp_at_omega


def stable_ff(tau_f):
    # G_f(s) = (b2*s^2 + b1*s + b0) / (1 + tau_f*s)^3.
    # Match the theoretical cancellation at DC and at 2*pi/30.
    # All poles are at -1/tau_f, so the approximation is stable and strictly proper.
    target = ideal_at_omega*(1+s*tau_f)**3
    b0 = ideal_dc
    b1 = target.imag/omega
    b2 = (b0-target.real)/omega**2
    return [b2, b1, b0], [tau_f**3, 3*tau_f**2, 3*tau_f, 1.0]


# Tune the stable approximation against the original nonlinear glucose disturbance.
candidates = (3.0, 5.0, 10.0, 15.0, 20.0)
glucose_off = simulate("glucose")
glucose_cc = simulate("glucose", cc=cc_gains(SELECTED_LAMBDA))
glucose_static = simulate("glucose", ff=([ideal_dc], [1.0]))
glucose_dynamic = {tau_f: simulate("glucose", ff=stable_ff(tau_f)) for tau_f in candidates}


def metrics(run):
    error = run["pv"]-run["sp"]
    active = error[AFTER_START]
    tail = error[LAST_TWO_CYCLES]
    states = run["states"]
    return {
        "IAE": trapezoid(np.abs(active), dx=DT),
        "Min PV-SP": active.min(),
        "Max PV-SP": active.max(),
        "Tail mean error": tail.mean(),
        "Tail PV peak-to-peak": np.ptp(tail),
        "Min inlet flow": run["mv"].min(),
        "Max inlet flow": run["mv"].max(),
        "Peak V error (L)": np.max(np.abs(states[0]-V_SP)),
        "Peak T error (°C)": np.max(np.abs(states[5]-T_SP)),
    }


ff_tuning = pd.DataFrame([
    {"Design": "Static", **metrics(glucose_static)},
    *[{"Design": f"Dynamic tau_f={tf:g}", **metrics(glucose_dynamic[tf])}
      for tf in candidates],
]).set_index("Design")
display(ff_tuning.round(5))
print(ff_tuning.round(5).to_string())
selected_tau = min(candidates, key=lambda tf: metrics(glucose_dynamic[tf])["IAE"])
ff_selected = stable_ff(selected_tau)
print(f"Selected dynamic tau_f = {selected_tau:g}")
print(f"FFC numerator: {ff_selected[0]}")
print(f"FFC denominator: {ff_selected[1]}")
print(f"DC gain: {ideal_dc:.6f}; design frequency: {omega:.6f} rad/model unit")
print(f"Ideal response at design frequency: {ideal_at_omega}")

fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
ax.plot(TIME, glucose_static["pv"], color="0.5", ls="--", label="Static FFC")
for tf in candidates:
    ax.plot(TIME, glucose_dynamic[tf]["pv"], lw=2.4 if tf==selected_tau else 1,
            label=f"Dynamic τf={tf:g}")
ax.axhline(CP_SP, ls=":", color="0.25", label="SP")
ax.set_xlim(0, END)
style_axis(ax, "Measured ethanol (g/L)")
ax.set_title("Q7(b) — Stable feedforward tuning on Figure 3")
ax.legend(ncol=2)
finish_figure(fig, "Q7b-feedforward-tuning.png")

# Q7(c) — Three configurations. FC and TC stay active in every run.
# The simultaneous disturbances are the most demanding case in Q6.
cases = {
    "Figure 3 glucose disturbance": (glucose_off, glucose_cc, glucose_dynamic[selected_tau]),
    "Simultaneous glucose and temperature disturbances": (
        simulate("both"),
        simulate("both", cc=cc_gains(SELECTED_LAMBDA)),
        simulate("both", ff=ff_selected),
    ),
}
names = ("No product controller", "Feedback-only CC", "Feedforward-only FFC")
colors = ("0.48", "#a34d31", "#155b83")
rows = []
for case, runs in cases.items():
    for name, run in zip(names, runs):
        rows.append({"Scenario": case, "Controller": name, **metrics(run)})
results = pd.DataFrame(rows).set_index(["Scenario","Controller"])
display(results.round(5))
print(results.round(5).to_string())

fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), layout="constrained")
for ax, (case, runs) in zip(axes, cases.items()):
    for name, color, run in zip(names, colors, runs):
        ax.plot(TIME, run["pv"], color=color, label=name)
    ax.axhline(CP_SP, color="0.2", ls="--", label="Nominal product SP")
    ax.set_title(case)
    style_axis(ax, "Measured ethanol (g/L)")
    ax.legend()
fig.suptitle("Q7(c) — Product concentration and disturbance rejection")
finish_figure(fig, "Q7c-product-response.png")

fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), layout="constrained")
for ax, (case, runs) in zip(axes, cases.items()):
    for name, color, run in zip(names, colors, runs):
        ax.stairs(run["mv"], TIME, baseline=None, color=color, label=name)
    ax.axhline(F_IN, color="0.2", ls="--", label="Nominal inlet flow")
    ax.set_title(case)
    style_axis(ax, "Inlet flow (model flow units)")
    ax.legend()
fig.suptitle("Q7(c) — Manipulated inlet-flow comparison")
finish_figure(fig, "Q7c-inlet-flow.png")

