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

setup(['Q5-coolant-fit', 'Q5-feed-fit', 'Q5-setpoint-SP-PV', 'Q5-setpoint-MV', 'Q5-disturbance-SP-PV', 'Q5-disturbance-MV'])
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

# Q5(a): actual plant response to an open-loop coolant step, 18 → 19.
coolant_step = 1.0
time = np.linspace(0.0, 400.0, 2001)
temperature_initial = float(x0[5])

solution = solve_ivp(
    model,
    (time[0], time[-1]),
    x0,
    args=(
        lambda t: 51.0,                 # Fi
        lambda t: 51.0,                 # Fe
        lambda t: 25.0,                 # Tin
        lambda t: 60.0,                 # Cs,in
        lambda t: 18.0 + coolant_step,  # Fj
    ),
    method="BDF",
    t_eval=time,
    rtol=1e-8,
    atol=1e-10,
)
if not solution.success:
    raise RuntimeError(solution.message)

temperature = solution.y[5]
temperature_change = temperature - temperature_initial
temperature_gain = temperature_change[-1] / coolant_step

# Fit the actual response first. The measurement delay is added afterward.
fit_window = time <= 100.0

def first_order_change(t, tau):
    return temperature_gain * coolant_step * (1.0 - np.exp(-t / tau))

fit = least_squares(
    lambda p: (
        first_order_change(time[fit_window], p[0])
        - temperature_change[fit_window]
    ),
    x0=[30.0],
    bounds=([1e-6], [np.inf]),
)
if not fit.success:
    raise RuntimeError(fit.message)

temperature_tau = float(fit.x[0])

print(f"Initial reactor temperature: {temperature_initial:.4f} °C")
print(f"Final reactor temperature:   {temperature[-1]:.4f} °C")
print(f"Gain: {temperature_gain:.4f} °C per coolant-flow unit")
print(f"Time constant: {temperature_tau:.2f} model time units")
print(f"Measurement delay: {T_DELAY:g} model time units")

# Add the imposed delay to both curves for a like-for-like comparison.
measured_time = np.r_[0.0, time + T_DELAY]
measured_temperature = np.r_[temperature_initial, temperature]

fitted_temperature = temperature_initial + first_order_change(
    np.maximum(measured_time - T_DELAY, 0.0), temperature_tau
)

plt.figure(figsize=(8, 4))
plt.plot(measured_time, measured_temperature, label="Nonlinear plant with delay")
plt.plot(measured_time, fitted_temperature, "--", label="Fitted first-order model")
plt.axvline(T_DELAY, color="0.5", linestyle=":", label="Measurement delay")
plt.xlim(0, 150)
plt.xlabel("Time (model time units)")
plt.ylabel("Measured reactor temperature (°C)")
plt.title("Q5(a) — Reactor temperature response to coolant flow 18 → 19")
plt.grid(alpha=0.25)
plt.legend()
plt.show()

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

# Feed-temperature disturbance test: 25 → 26 °C at t = 0.
feed_temperature_nominal = 25.0
feed_temperature_step = 1.0
disturbance_time = np.linspace(0.0, 400.0, 2001)
reactor_temperature_nominal = float(x0[5])

disturbance_solution = solve_ivp(
    model,
    (disturbance_time[0], disturbance_time[-1]),
    x0,
    args=(
        lambda t: 51.0,  # Reactor inlet flow, Fi
        lambda t: 51.0,  # Reactor outlet flow, Fe
        lambda t: feed_temperature_nominal + feed_temperature_step,
        lambda t: 60.0,  # Inlet glucose concentration, Cs,in
        lambda t: 18.0,  # Jacket coolant flow, Fj, held fixed
    ),
    method="BDF",
    t_eval=disturbance_time,
    rtol=1e-8,
    atol=1e-10,
)
if not disturbance_solution.success:
    raise RuntimeError(disturbance_solution.message)

# Reactor temperature is state 5. Estimate the gain from its final change.
reactor_temperature = disturbance_solution.y[5]
reactor_temperature_change = (
    reactor_temperature - reactor_temperature_nominal
)
disturbance_gain = reactor_temperature_change[-1] / feed_temperature_step

# Hold the gain fixed and fit the time constant over the first 100 units.
fit_window = disturbance_time <= 100.0

def fitted_disturbance_change(t, tau):
    return disturbance_gain * feed_temperature_step * (
        1.0 - np.exp(-t / tau)
    )

disturbance_fit = least_squares(
    lambda params: (
        fitted_disturbance_change(disturbance_time[fit_window], params[0])
        - reactor_temperature_change[fit_window]
    ),
    x0=[30.0],
    bounds=([1e-6], [np.inf]),
)
if not disturbance_fit.success:
    raise RuntimeError(disturbance_fit.message)

disturbance_tau = float(disturbance_fit.x[0])

print(f"Initial reactor temperature: {reactor_temperature_nominal:.4f} °C")
print(f"Final reactor temperature:   {reactor_temperature[-1]:.4f} °C")
print(f"Disturbance gain: {disturbance_gain:.4f} °C/°C")
print(f"Time constant:    {disturbance_tau:.2f} model time units")
print(f"Sensor delay:     {T_DELAY:g} model time units")

# Apply the supplied sensor delay once, after fitting the actual response.
measured_time = np.r_[0.0, disturbance_time + T_DELAY]
measured_temperature = np.r_[reactor_temperature_nominal, reactor_temperature]

fitted_measured_temperature = (
    reactor_temperature_nominal
    + fitted_disturbance_change(
        np.maximum(measured_time - T_DELAY, 0.0), disturbance_tau
    )
)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(measured_time, measured_temperature, label="Nonlinear simulation")
ax.plot(
    measured_time, fitted_measured_temperature, "--",
    label="Fitted first-order model",
)
ax.axvline(T_DELAY, color="0.5", linestyle=":", label="End of sensor delay")
ax.set(
    title="Feed-temperature disturbance test: 25 → 26 °C",
    xlabel="Time (model time units)",
    ylabel="Measured reactor temperature (°C)",
    xlim=(0, 150),
)
ax.grid(alpha=0.25)
ax.legend()
plt.show()
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp


# Operating point and PI controller settings
initial_state = np.asarray(x0, dtype=float)
volume_setpoint = 1000.0
nominal_temperature = initial_state[5]
nominal_reactor_flow = 51.0
nominal_coolant_flow = 18.0

# Q4 volume PI controller (FC), selected λ = 8
volume_kc = -0.25
volume_ti = 16.0  # model time units

# Q5(b) temperature PI controller (TC), direct synthesis with λ = 9
temperature_process_gain = -0.2014  # °C per coolant-flow unit
temperature_process_tau = 28.66      # model time units
temperature_lambda = 9.0
temperature_kc = temperature_process_tau / (
    temperature_process_gain * (temperature_lambda + T_DELAY)
)
temperature_ti = temperature_process_tau

sample_interval = 1.0  # model time unit
delay_samples = int(round(T_DELAY / sample_interval))
test_start = 20.0
final_time = 400.0
model_units_per_minute = 1.0  # Assumed conversion for Figure 2

time = np.arange(0.0, final_time + sample_interval, sample_interval)
measurement_indices = np.maximum(np.arange(time.size) - delay_samples, 0)
disturbance_knots = test_start + model_units_per_minute * np.array(
    [0.0, 20.0, 50.0, 70.0]
)

print(f"TC: Kc = {temperature_kc:.4f}, Ti = {temperature_ti:.2f}")
print(f"FC: Kc = {volume_kc:.4f}, Ti = {volume_ti:.2f}")


def nominal_feed_temperature(t):
    return 25.0


def figure_2_feed_temperature(t):
    """Return absolute inlet temperature for the ramp–hold–ramp."""
    return float(np.interp(
        t, disturbance_knots, [25.0, 35.0, 35.0, 25.0]
    ))


def simulate_temperature_test(setpoint_step, feed_temperature):
    states = np.empty((initial_state.size, time.size))
    states[:, 0] = initial_state

    temperature_sp = nominal_temperature + setpoint_step * (time >= test_start)
    coolant_flow = np.empty(time.size - 1)

    volume_integral = 0.0
    temperature_integral = 0.0

    for k in range(time.size - 1):
        measured_index = measurement_indices[k]

        # FC uses delayed volume and adjusts reactor outlet flow.
        volume_error = volume_setpoint - states[0, measured_index]
        outlet_command = nominal_reactor_flow + volume_kc * (
            volume_error + volume_integral / volume_ti
        )

        # TC uses delayed reactor temperature and adjusts jacket coolant flow.
        temperature_error = temperature_sp[k] - states[5, measured_index]
        requested_coolant = nominal_coolant_flow + temperature_kc * (
            temperature_error + temperature_integral / temperature_ti
        )
        coolant_command = max(0.0, requested_coolant)
        coolant_flow[k] = coolant_command

        # Hold the controller commands over one sampling interval.
        # The feed-temperature disturbance varies continuously during its ramps.
        solution = solve_ivp(
            model,
            (time[k], time[k + 1]),
            states[:, k],
            args=(
                lambda t: nominal_reactor_flow,
                lambda t: outlet_command,
                feed_temperature,
                lambda t: 60.0,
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

        # At the zero-flow limit, integrate only if the error raises flow.
        if requested_coolant > 0.0 or temperature_error < 0.0:
            temperature_integral += temperature_error * sample_interval

    return {
        "sp": temperature_sp,
        "pv": states[5, measurement_indices],
        "mv": coolant_flow,
        "states": states,
    }


# Q5(c) — Run the two tests separately from the same initial state.
tracking_run = simulate_temperature_test(1.0, nominal_feed_temperature)
disturbance_run = simulate_temperature_test(0.0, figure_2_feed_temperature)


def plot_temperature_test(run, title, event_times, plot_end):
    # Figure 1: SP and measured PV together.
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    ax.step(time, run["sp"], where="post", linestyle="--", label="Temperature SP")
    ax.plot(time, run["pv"], label="Measured reactor temperature (PV)")
    for event in event_times:
        ax.axvline(event, color="0.7", linestyle=":")
    ax.set(
        title=f"{title} — SP and PV",
        xlabel="Time (model units)",
        ylabel="Reactor temperature (°C)",
        xlim=(0, plot_end),
    )
    ax.grid(alpha=0.25)
    ax.legend()
    plt.show()

    # Figure 2: MV in its own figure.
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    ax.stairs(run["mv"], time, baseline=None, label="Jacket coolant flow (MV)")
    ax.axhline(
        nominal_coolant_flow, color="0.5", linestyle="--", label="Nominal flow"
    )
    for event in event_times:
        ax.axvline(event, color="0.7", linestyle=":")
    ax.set(
        title=f"{title} — MV",
        xlabel="Time (model units)",
        ylabel="Jacket coolant flow (simulator units)",
        xlim=(0, plot_end),
    )
    ax.grid(alpha=0.25)
    ax.legend()
    plt.show()


plot_temperature_test(
    tracking_run,
    "Temperature setpoint tracking: +1 °C",
    [test_start],
    plot_end=140.0,
)
plot_temperature_test(
    disturbance_run,
    "Figure 2 inlet-temperature disturbance",
    disturbance_knots,
    plot_end=final_time,
)

# Q5(c) — Summarize both tests numerically.
after_start = time >= test_start
elapsed_time = time[after_start] - test_start
performance_rows = []

for name, run in [
    ("+1 °C setpoint step", tracking_run),
    ("Figure 2 disturbance", disturbance_run),
]:
    pv_after_start = run["pv"][after_start]
    target = run["sp"][-1]
    outside_band = np.flatnonzero(np.abs(pv_after_start - target) > 0.02)

    if outside_band.size == 0:
        settling_time = 0.0
    elif outside_band[-1] == elapsed_time.size - 1:
        settling_time = np.nan
    else:
        settling_time = elapsed_time[outside_band[-1] + 1]

    performance_rows.append({
        "Test": name,
        "Final SP (°C)": target,
        "Minimum PV (°C)": pv_after_start.min(),
        "Maximum PV (°C)": pv_after_start.max(),
        "Final PV (°C)": run["pv"][-1],
        "Settling time within ±0.02 °C (model units)": settling_time,
        "Minimum coolant flow": run["mv"].min(),
        "Peak coolant flow": run["mv"].max(),
        "Final coolant flow": run["mv"][-1],
        "Maximum volume error (L)": np.max(
            np.abs(run["states"][0] - volume_setpoint)
        ),
    })

print("\nQ5(c) — Closed-loop performance")
display(
    pd.DataFrame(performance_rows).set_index("Test")
)

# Q5(d) — Compare the variables that TC and FC do not directly control.
# State order: V, biomass, ethanol, residual glucose, dissolved oxygen, T, Tj.
uncontrolled_indices = [1, 2, 3, 4, 6]
uncontrolled_names = [
    "Biomass (g/L)",
    "Ethanol (g/L)",
    "Residual glucose (g/L)",
    "Dissolved oxygen (mg/L)",
    "Jacket temperature (°C)",
]

tracking_states = tracking_run["states"][uncontrolled_indices]
disturbance_states = disturbance_run["states"][uncontrolled_indices]
disturbance_after_start = disturbance_states[:, after_start]

uncontrolled_table = pd.DataFrame({
    "Nominal": initial_state[uncontrolled_indices],
    "Final after setpoint step": tracking_states[:, -1],
    "Minimum during Figure 2 test": disturbance_after_start.min(axis=1),
    "Maximum during Figure 2 test": disturbance_after_start.max(axis=1),
    "Final after Figure 2 test": disturbance_states[:, -1],
}, index=uncontrolled_names)

print("\nQ5(d) — Uncontrolled process variables")
display(uncontrolled_table)
