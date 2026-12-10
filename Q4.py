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

setup(['Q4-identification', 'Q4-disturbance-SP-PV', 'Q4-disturbance-MV', 'Q4-uncontrolled', 'Q4-tracking-sweep', 'Q4-setpoint-SP-PV', 'Q4-setpoint-MV'])
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp


# Shared operating conditions
nominal_inlet_flow = 51.0
nominal_outlet_flow = 51.0
nominal_coolant_flow = 18.0
nominal_feed_temperature = 25.0
nominal_feed_glucose = 60.0
nominal_volume = float(x0[0])

sample_interval = 1.0  # model time unit
delay_samples = int(round(T_DELAY / sample_interval))
event_time = 100.0
final_time = 400.0
selected_tuning = 8.0
x0 = [1000, 0.90467678228155, 12.51524128083789, 29.73892382828279, 3.10695341758232, 29.57321214183856, 27.05393890970931]



def plant_inputs(inlet_flow, outlet_flow):
    """Return the input functions in the starter model's argument order."""
    return (
        lambda t: inlet_flow,
        lambda t: outlet_flow,
        lambda t: nominal_feed_temperature,
        lambda t: nominal_feed_glucose,
        lambda t: nominal_coolant_flow,
    )


# Q4(a) — Open-loop identification: step Fout from 51 to 52.
outlet_step = 1.0
step_time = np.linspace(0.0, 40.0, 401)

step_solution = solve_ivp(
    model,
    (step_time[0], step_time[-1]),
    x0,
    args=plant_inputs(nominal_inlet_flow, nominal_outlet_flow + outlet_step),
    method="BDF",
    t_eval=step_time,
    rtol=1e-7,
    atol=1e-9,
)
if not step_solution.success:
    raise RuntimeError(step_solution.message)

volume_slope = np.polyfit(step_solution.t, step_solution.y[0], 1)[0]
integrating_gain = volume_slope / outlet_step

print(f"Q4(a) volume slope: {volume_slope:.3f} L per model time unit")
print(f"Identified integrating gain: {integrating_gain:.3f}")

measured_step_time = np.r_[0.0, step_time + T_DELAY]
measured_step_volume = np.r_[nominal_volume, step_solution.y[0]]
fitted_step_volume = nominal_volume + (
    integrating_gain * outlet_step
    * np.maximum(measured_step_time - T_DELAY, 0.0)
)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(measured_step_time, measured_step_volume, label="Simulated measurement")
ax.plot(measured_step_time, fitted_step_volume, "--", label="Integrating model")
ax.set(
    title="Q4(a) — Open-loop outlet-flow step, 51 → 52",
    xlabel="Time (model units)",
    ylabel="Reactor volume (L)",
)
ax.grid(alpha=0.25)
ax.legend()
plt.show()


# Q4(b) — One closed-loop PI simulator for both types of test.
def simulate_volume_fc(
    initial_state, tuning_time, *, inlet_flow_step=0.0, setpoint_step=0.0
):
    time = np.arange(0.0, final_time + sample_interval, sample_interval)
    states = np.empty((len(initial_state), time.size))
    states[:, 0] = initial_state
    outlet_flow = np.empty(time.size - 1)

    after_event = time >= event_time
    inlet_flow = nominal_inlet_flow + inlet_flow_step * after_event
    setpoint = nominal_volume + setpoint_step * after_event

    proportional_gain = 2.0 / (integrating_gain * tuning_time)
    integral_time = 2.0 * tuning_time
    integral_error = 0.0

    # Before t = 0, the measurement history is the initial state.
    measurement_indices = np.maximum(np.arange(time.size) - delay_samples, 0)

    for k in range(time.size - 1):
        measured_volume = states[0, measurement_indices[k]]
        error = setpoint[k] - measured_volume

        outlet_flow[k] = nominal_outlet_flow + proportional_gain * (
            error + integral_error / integral_time
        )

        # Hold both flows constant until the next controller update.
        solution = solve_ivp(
            model,
            (time[k], time[k + 1]),
            states[:, k],
            args=plant_inputs(inlet_flow[k], outlet_flow[k]),
            method="BDF",
            t_eval=[time[k + 1]],
            rtol=1e-7,
            atol=1e-9,
        )
        if not solution.success:
            raise RuntimeError(f"λ = {tuning_time:g}: {solution.message}")

        states[:, k + 1] = solution.y[:, -1]
        integral_error += error * sample_interval

    return {
        "time": time,
        "states": states,
        "setpoint": setpoint,
        "measured_volume": states[0, measurement_indices],
        "outlet_flow": outlet_flow,
    }


def settling_time(time, volume, target, band):
    """Return time after the event to enter and stay inside the band."""
    after_event = time >= event_time
    elapsed = time[after_event] - event_time
    outside = np.flatnonzero(np.abs(volume[after_event] - target) > band)

    if outside.size == 0:
        return 0.0
    if outside[-1] == elapsed.size - 1:
        return np.nan
    return elapsed[outside[-1] + 1]


# Q4(b–c) — Compare tunings under the same inlet-flow step, 51 → 61.
# The volume setpoint stays at 1000 L in every run.
disturbance_runs = {}
disturbance_rows = []

for tuning_time in (7.0, 8.0, 10.0, 12.0):
    run = simulate_volume_fc(x0, tuning_time, inlet_flow_step=10.0)
    disturbance_runs[tuning_time] = run

    volume = run["states"][0]
    volume_after_event = volume[run["time"] >= event_time]

    disturbance_rows.append({
        "λ (model units)": tuning_time,
        "Kc (flow units/L)": 2.0 / (integrating_gain * tuning_time),
        "Ti (model units)": 2.0 * tuning_time,
        "Peak volume (L)": volume_after_event.max(),
        "Minimum volume (L)": volume_after_event.min(),
        "Settling time within ±1 L (model units)": settling_time(
            run["time"], volume, nominal_volume, band=1.0
        ),
        "Peak outlet flow": run["outlet_flow"].max(),
    })

disturbance_table = pd.DataFrame(disturbance_rows).set_index("λ (model units)")
print("\nQ4(b–c) — Inlet-flow disturbance rejection")
display(disturbance_table)

fig, ax = plt.subplots(figsize=(9, 4))
for tuning_time, run in disturbance_runs.items():
    ax.plot(run["time"], run["measured_volume"], label=f"PV, λ = {tuning_time:g}")

ax.axhline(nominal_volume, color="black", linestyle="--", label="Volume SP")
ax.axvline(event_time, color="0.6", linestyle=":")
ax.set(
    title="Q4(c) — Volume response to the inlet-flow step",
    xlim=(90, 200),
    xlabel="Time (model units)",
    ylabel="Measured volume (L)",
)
ax.grid(alpha=0.25)
ax.legend()
plt.show()

fig, ax = plt.subplots(figsize=(9, 4))
for tuning_time, run in disturbance_runs.items():
    ax.stairs(
        run["outlet_flow"], run["time"], baseline=None,
        label=f"MV, λ = {tuning_time:g}",
    )

ax.axhline(61.0, color="black", linestyle="--", label="Final inlet flow")
ax.axvline(event_time, color="0.6", linestyle=":")
ax.set(
    title="Q4(c) — Outlet-flow commands",
    xlim=(90, 200),
    xlabel="Time (model units)",
    ylabel="Outlet flow (simulator units)",
)
ax.grid(alpha=0.25)
ax.legend()
plt.show()


# Q4(d) — Uncontrolled variables under the inlet-flow disturbance.
# selected_run = disturbance_runs[selected_tuning]
selected_run = simulate_volume_fc(
    x0,
    selected_tuning,
    inlet_flow_step=0.0,
    setpoint_step=10.0,
)
uncontrolled_names = [
    ("Biomass", "g/L"),
    ("Ethanol", "g/L"),
    ("Residual glucose", "g/L"),
    ("Dissolved oxygen", "mg/L"),
    ("Reactor temperature", "°C"),
    ("Jacket temperature", "°C"),
]

before = selected_run["states"][1:, 0]
final = selected_run["states"][1:, -1]
uncontrolled_table = pd.DataFrame(
    {
        # "Before disturbance": before,
        "Before setpoint step": before,
        f"At model time {final_time:g}": final,
        "Change": final - before,
    },
    index=[f"{name} ({unit})" for name, unit in uncontrolled_names],
)
print(f"\nUncontrolled states — 1000 → 1010 L setpoint step, λ = {selected_tuning:g}")
# print(f"\nQ4(d) — Uncontrolled states with λ = {selected_tuning:g}")
display(uncontrolled_table)

fig, axes = plt.subplots(
    3, 2, figsize=(10, 8), sharex=True, constrained_layout=True
)
for index, (ax, (name, unit)) in enumerate(
    zip(axes.flat, uncontrolled_names), start=1
):
    ax.plot(selected_run["time"], selected_run["states"][index], label="FC active")
    ax.axhline(
        selected_run["states"][index, 0],
        color="0.4", linestyle="--", label="Nominal value",
    )
    ax.axvline(event_time, color="0.6", linestyle=":")
    ax.set(title=name, ylabel=unit, xlim=(90, final_time))
    ax.grid(alpha=0.25)

axes[0, 0].legend()
fig.supxlabel("Time (model units)")
# fig.suptitle(f"Q4(d) — Uncontrolled variables with λ = {selected_tuning:g}")
fig.suptitle("Uncontrolled variables after the 1000 → 1010 L setpoint step")
plt.show()


# Additional test — Change the setpoint while holding inlet flow at 51.
tracking_steps = (1.0, 10.0, -10.0)
tracking_rows = []

fig, axes = plt.subplots(
    2, 3, figsize=(15, 6), sharex=True, constrained_layout=True
)

for column, step_size in enumerate(tracking_steps):
    run = simulate_volume_fc(x0, selected_tuning, setpoint_step=step_size)

    time = run["time"]
    volume = run["states"][0]
    target = nominal_volume + step_size
    after_event = time >= event_time
    volume_after_event = volume[after_event]

    # Measure overshoot beyond the target in the direction of the step.
    direction = np.sign(step_size)
    overshoot = max(0.0, np.max(direction * (volume_after_event - target)))
    tracking_band = 0.02 * abs(step_size)

    tracking_rows.append({
        "Setpoint step (L)": step_size,
        "Target (L)": target,
        "Minimum volume (L)": volume_after_event.min(),
        "Maximum volume (L)": volume_after_event.max(),
        "Final volume (L)": volume[-1],
        "Overshoot beyond target (L)": overshoot,
        "Overshoot (% of step)": 100.0 * overshoot / abs(step_size),
        "Settling time within 2% of step (model units)": settling_time(
            time, volume, target, tracking_band
        ),
        "Final outlet flow": run["outlet_flow"][-1],
    })

    ax_volume, ax_flow = axes[:, column]

    ax_volume.step(
        time, run["setpoint"], where="post", linestyle="--", label="Setpoint"
    )
    ax_volume.plot(time, volume, label="Actual volume")
    ax_volume.plot(time, run["measured_volume"], ":", label="Measured volume")
    ax_volume.set(
        title=f"{nominal_volume:g} → {target:g} L",
        ylabel="Volume (L)",
    )

    ax_flow.stairs(run["outlet_flow"], time, baseline=None, label="Outlet flow")
    ax_flow.axhline(nominal_outlet_flow, color="0.4", linestyle="--")
    ax_flow.set(xlabel="Time (model units)", ylabel="Outlet flow")

    for ax in (ax_volume, ax_flow):
        ax.axvline(event_time, color="0.6", linestyle=":")
        ax.set_xlim(90, 165)
        ax.grid(alpha=0.25)

axes[0, 0].legend(fontsize=8)
fig.suptitle(f"Setpoint tracking with λ = {selected_tuning:g} and inlet flow fixed at 51")
plt.show()

tracking_table = pd.DataFrame(tracking_rows).set_index("Setpoint step (L)")
print("\nSetpoint tracking — settling band is ±2% of the commanded step")
display(tracking_table)


for label, rr in [('Disturbance',disturbance_runs[8.0]),('Setpoint',selected_run)]:
    print(label,'Q4 state changes',rr['states'][1:,-1]-rr['states'][1:,0])
run=selected_run
fig,ax=plt.subplots(figsize=(8,3.5))
ax.step(run['time'],run['setpoint'],where='post',ls='--',label='SP')
ax.plot(run['time'],run['measured_volume'],label='PV')
ax.plot(run['time'],run['states'][0],':',label='Actual')
ax.set(xlim=(90,190),xlabel='Time (tu)',ylabel='Volume (L)'); ax.grid(alpha=.2); ax.legend(); plt.show()
fig,ax=plt.subplots(figsize=(8,3.5))
ax.stairs(run['outlet_flow'],run['time'],label='MV')
ax.set(xlim=(90,190),xlabel='Time (tu)',ylabel='Outlet flow'); ax.grid(alpha=.2); ax.legend(); plt.show()
