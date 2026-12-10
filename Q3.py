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

setup(['Q3-sensitivity'])
# Q 3.1
from scipy.optimize import root

nominal_volume = x0[0]
initial_guess = np.asarray(x0[1:], dtype=float)

def calculate_steady_state(feed_glucose, feed_temperature, guess):
    def residual(other_states):
        states = np.r_[nominal_volume, other_states]

        derivatives = model(
            0.0,
            states,
            Fi=lambda t: 51.0,
            Fe=lambda t: 51.0,
            T_in=lambda t: feed_temperature,
            cS_in=lambda t: feed_glucose,
            Fag=lambda t: 18.0,
        )
        return np.asarray(derivatives[1:])

    solution = root(residual, guess, tol=1e-10)
    max_residual = np.max(np.abs(residual(solution.x)))

    if max_residual > 1e-8 or not np.all(np.isfinite(solution.x)):
        raise RuntimeError(f"Steady-state solve failed: {solution.message}")
    if np.any(solution.x[:4] <= 0):
        raise RuntimeError("The solver left the positive-concentration branch.")

    return solution.x


nominal = calculate_steady_state(60.0, 25.0, initial_guess)
glucose_case = calculate_steady_state(40.0, 25.0, nominal)
temperature_case = calculate_steady_state(60.0, 23.0, nominal)

labels = [
    "Biomass (g/L)",
    "Ethanol (g/L)",
    "Residual glucose (g/L)",
    "Dissolved oxygen (mg/L)",
    "Reactor temperature (°C)",
    "Jacket temperature (°C)",
]

print(f"{'Output':<26} {'Nominal':>9} {'Glucose case':>14} {'Temp. case':>12}")
for label, baseline, glucose, temperature in zip(
    labels, nominal, glucose_case, temperature_case
):
    print(f"{label:<26} {baseline:9.3f} {glucose:14.3f} {temperature:12.3f}")

ethanol_glucose_pct = 100 * (glucose_case[1] - nominal[1]) / nominal[1]
ethanol_temperature_pct = 100 * (temperature_case[1] - nominal[1]) / nominal[1]

print(f"\nEthanol change, glucose disturbance: {ethanol_glucose_pct:+.2f}%")
print(f"Ethanol change, temperature disturbance: {ethanol_temperature_pct:+.2f}%")

# Q 3.2
# Nominal inputs and disturbance-axis scales
feed_glucose_nominal = 60.0  # g/L
feed_temperature_nominal = 25.0  # °C
glucose_scale = 60.0  # g/L
temperature_scale = 25.0  # °C interval

# Central differences using ±1 g/L and ±1 °C
glucose_step = 1.0  # g/L
temperature_step = 1.0  # °C

glucose_gradient = (
    calculate_steady_state(61.0, 25.0, nominal)
    - calculate_steady_state(59.0, 25.0, nominal)
) / (2 * glucose_step)

temperature_gradient = (
    calculate_steady_state(60.0, 26.0, nominal)
    - calculate_steady_state(60.0, 24.0, nominal)
) / (2 * temperature_step)

# Multiply by the physical input change per percentage point.
glucose_slope = glucose_gradient * glucose_scale / 100
temperature_slope = temperature_gradient * temperature_scale / 100

outputs = [
    (1, "Ethanol", "Ethanol change (%)"),
    (4, "Reactor temperature", "Reactor temperature change (°C)"),
    (0, "Biomass", "Biomass change (%)"),
    (2, "Residual glucose", "Residual glucose change (%)"),
]

# Sweep one disturbance at a time from −20% to +20%.
disturbance_percent = np.arange(-20, 21, 5)

glucose_steady_states = np.array([
    calculate_steady_state(
        feed_glucose_nominal + change * glucose_scale / 100,
        feed_temperature_nominal,
        nominal,
    )
    for change in disturbance_percent
])

temperature_steady_states = np.array([
    calculate_steady_state(
        feed_glucose_nominal,
        feed_temperature_nominal + change * temperature_scale / 100,
        nominal,
    )
    for change in disturbance_percent
])

fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

for axis, (index, title, ylabel) in zip(axes.flat, outputs):
    glucose_change = glucose_steady_states[:, index] - nominal[index]
    temperature_change = temperature_steady_states[:, index] - nominal[index]

    # Concentrations use percent change. Temperature uses a °C difference.
    output_scale = 1.0 if index == 4 else 100 / nominal[index]

    print(
        f"{title:<22} "
        f"glucose slope = {glucose_slope[index] * output_scale:+.4f}, "
        f"Tin slope = {temperature_slope[index] * output_scale:+.4f}"
    )

    axis.plot(
        disturbance_percent, glucose_change * output_scale,
        "o-", label="Feed glucose disturbance"
    )
    axis.plot(
        disturbance_percent, temperature_change * output_scale,
        "s-", label="Inlet temperature disturbance"
    )
    axis.axhline(0, color="0.7", linewidth=0.8)
    axis.axvline(0, color="0.7", linewidth=0.8)
    axis.set(title=title, xlabel="Scaled input disturbance (%)", ylabel=ylabel)
    axis.grid(alpha=0.25)
    axis.legend()

plt.show()

#Q 3.3
import pandas as pd


# Four steady-state solves, changing one input at a time.
glucose_low = calculate_steady_state(59.0, 25.0, nominal)
glucose_high = calculate_steady_state(61.0, 25.0, nominal)
temperature_low = calculate_steady_state(60.0, 24.0, nominal)
temperature_high = calculate_steady_state(60.0, 26.0, nominal)

# Raw gains per g/L of feed glucose and per °C of inlet temperature.
glucose_gain = (glucose_high - glucose_low) / (61.0 - 59.0)
temperature_gain = (temperature_high - temperature_low) / (26.0 - 24.0)

glucose_change_per_pp = 0.60      # g/L per percentage point
temperature_change_per_pp = 0.25  # °C per percentage point

# Indices in the six-state array returned by calculate_steady_state().
outputs = [
    (1, "Ethanol concentration", "%/pp"),
    (4, "Reactor temperature", "°C/pp"),
    (0, "Biomass concentration", "%/pp"),
    (2, "Residual glucose", "%/pp"),
]

rows = []
for index, output_name, unit in outputs:
    output_scale = 100.0 / nominal[index] if unit == "%/pp" else 1.0

    from_glucose = glucose_gain[index] * glucose_change_per_pp * output_scale
    from_temperature = (
        temperature_gain[index] * temperature_change_per_pp * output_scale
    )

    rows.append({
        "Steady-state output": output_name,
        "Feed glucose gain": from_glucose,
        "Inlet temperature gain": from_temperature,
        "Gain unit": unit,
        "Larger absolute gain": (
            "Feed glucose"
            if abs(from_glucose) > abs(from_temperature)
            else "Inlet temperature"
        ),
    })

gain_table = pd.DataFrame(rows).set_index("Steady-state output")

display(gain_table)



