# Bioreactor Dynamic Simulation & Physical Equations

This document summarizes the mathematical model, operating inputs, state variables, and software architecture used in `sf_bioc_with_guide.ipynb` to simulate a 7-state continuous/fed-batch bioreactor over 1,000 hours with a 3-hour measurement time delay (`T_DELAY = 3` hours) and a 1-hour control interval (`T_POINT = 100` samples/hour).

---

## 1. Operating Inputs & State Variables

### External Operating Inputs (Manipulated & Disturbance Variables)

These 5 inputs enter `model()` at every time $t$ (either as continuous callable functions of $t$ or as 100-point arrays over `[i, i+1]`):

| Symbol | Code Variable | Physical Meaning | Nominal Value |
| :--- | :--- | :--- | :--- |
| $F_i$ | `Fi` | Inlet feed volumetric flow rate ($\text{L/h}$) | $51$ (steps to $61$ at $t = 100$) |
| $F_e$ | `Fe` | Outlet effluent volumetric flow rate ($\text{L/h}$) | $51$ |
| $T_{in}$ | `T_in` | Inlet feed temperature ($^\circ\text{C}$) | $25$ |
| $c_{S,in}$ | `cS_in` | Inlet substrate concentration ($\text{g/L}$) | $60$ |
| $F_{ag}$ | `Fag` | Cooling jacket water flow rate ($\text{L/h}$) | $18$ |

### State Variables (`vars`)

The 7 state variables integrated over time by `scipy.integrate.solve_ivp`:

| Symbol | Code Variable | Physical Meaning | Initial Steady State (`x0`) |
| :--- | :--- | :--- | :--- |
| $V$ | `V` | Reactor liquid volume ($\text{L}$) | $1000$ |
| $c_X$ | `cX` | Biomass (cell) concentration ($\text{g/L}$) | $0.904677$ |
| $c_P$ | `cP` | Product concentration ($\text{g/L}$) | $12.515241$ |
| $c_S$ | `cS` | Substrate concentration ($\text{g/L}$) | $29.738924$ |
| $c_{O2}$ | `cO2` | Dissolved oxygen concentration ($\text{mg/L}$) | $3.106953$ |
| $T$ | `T` | Reactor broth temperature ($^\circ\text{C}$) | $29.573212$ |
| $T_{ag}$ | `Tag` | Cooling jacket temperature ($^\circ\text{C}$) | $27.053939$ |

---

## 2. Intermediate Physical & Kinetic Equations

Before evaluating the state derivatives, `model()` computes temperature-dependent solubility, ionic salting-out effects, oxygen transfer, and kinetic rates:

### A. Pure-Water Oxygen Solubility ($c_{0,st}$)

Empirical polynomial correlation for dissolved oxygen saturation in pure water ($\text{mg/L}$) as a function of reactor temperature $T$ ($^\circ\text{C}$):

$$
c_{0,st} = 14.16 - 0.3943\,T + 0.007714\,T^2 - 0.0000646\,T^3
$$

### B. Ionic Strength ($I_i$) & Salting-Out Oxygen Saturation ($c_{st}$)

Dissolved salt masses ($m_{\text{NaCl}} = 500\text{ g}$, $m_{\text{CaCO}_3} = 100\text{ g}$, $m_{\text{MgCl}_2} = 100\text{ g}$) and fixed $\text{pH} = 6$ determine ion concentrations ($\text{g}_{\text{ion}}/\text{L}$):

$$
c_{\text{Na}} = \frac{m_{\text{NaCl}}}{M_{\text{NaCl}}} \frac{M_{\text{Na}}}{V}, \quad c_{\text{Ca}} = \frac{m_{\text{CaCO}_3}}{M_{\text{CaCO}_3}} \frac{M_{\text{Ca}}}{V}, \quad c_{\text{Mg}} = \frac{m_{\text{MgCl}_2}}{M_{\text{MgCl}_2}} \frac{M_{\text{Mg}}}{V}
$$

$$
c_{\text{Cl}} = \left(\frac{m_{\text{NaCl}}}{M_{\text{NaCl}}} + 2\frac{m_{\text{MgCl}_2}}{M_{\text{MgCl}_2}}\right) \frac{M_{\text{Cl}}}{V}, \quad c_{\text{CO}_3} = \frac{m_{\text{CaCO}_3}}{M_{\text{CaCO}_3}} \frac{M_{\text{CO}_3}}{V}
$$

$$
c_{\text{H}} = 10^{-\text{pH}}, \quad c_{\text{OH}} = 10^{-(14 - \text{pH})}
$$

Each ion's contribution to ionic strength is $I_i = \frac{1}{2} c_i z_i^2$, reducing equilibrium oxygen solubility via the Sechenov/Schumpe salting-out relation:

$$
c_{st} = c_{0,st} \cdot 10^{-\sum H_i I_i}
$$

### C. Mass Transfer Coefficient ($K_La$) & Oxygen Uptake Rate ($r_{O2}$)

$$
K_La = K_{La0}\,(1.024)^{(T - 20)}
$$

$$
r_{O2} = \frac{\mu_{O2}\,c_{O2}\,c_X}{Y_{O2}\,(K_{O2} + c_{O2})} \times 1000 \quad \left[\frac{\text{mg}}{\text{L}\cdot\text{h}}\right]
$$

### D. Temperature-Dependent Specific Growth Rate ($\mu_X$)

Dual-Arrhenius kinetic expression accounting for thermal growth activation ($E_{a1}$) and thermal deactivation ($E_{a2}$):

$$
\mu_X = A_1 \exp\!\left(\frac{-E_{a1}}{R(T + 273)}\right) - A_2 \exp\!\left(\frac{-E_{a2}}{R(T + 273)}\right)
$$

---

## 3. Governing Differential Equations ($\frac{d\mathbf{x}}{dt}$)

1. **Total Liquid Volume Balance ($\text{L/h}$):**

$$
\frac{dV}{dt} = F_i - F_e
$$

2. **Biomass Concentration Balance ($\text{g/(L}\cdot\text{h)}$)** — Monod growth with product inhibition minus dilution washout:

$$
\frac{dc_X}{dt} = \mu_X \, c_X \, \frac{c_S}{K_s + c_S} \, e^{-K_p c_P} - \frac{F_e}{V}\,c_X
$$

3. **Product Concentration Balance ($\text{g/(L}\cdot\text{h)}$)** — Growth-associated product synthesis with product inhibition minus washout:

$$
\frac{dc_P}{dt} = \mu_P \, c_X \, \frac{c_S}{K_{s1} + c_S} \, e^{-K_{p1} c_P} - \frac{F_e}{V}\,c_P
$$

4. **Substrate Concentration Balance ($\text{g/(L}\cdot\text{h)}$)** — Consumption for cell growth ($R_{sx}$) and product formation ($R_{sp}$), plus feed inflow minus outflow:

$$
\frac{dc_S}{dt} = -\frac{1}{R_{sx}}\left(\mu_X \, c_X \, \frac{c_S}{K_s + c_S} \, e^{-K_p c_P}\right) - \frac{1}{R_{sp}}\left(\mu_P \, c_X \, \frac{c_S}{K_{s1} + c_S} \, e^{-K_{p1} c_P}\right) + \frac{F_i}{V}\,c_{S,in} - \frac{F_e}{V}\,c_S
$$

5. **Dissolved Oxygen Balance ($\text{mg/(L}\cdot\text{h)}$)** — Gas-to-liquid mass transfer minus biological oxygen uptake and outflow:

$$
\frac{dc_{O2}}{dt} = K_La\,(c_{st} - c_{O2}) - r_{O2} - \frac{F_e}{V}\,c_{O2}
$$

6. **Reactor Broth Energy Balance ($^\circ\text{C/h}$)** — Metabolic heat generation, heat exchange with the cooling jacket, and inlet/outlet stream enthalpies:

$$
\frac{dT}{dt} = \frac{\frac{1}{32}\,V\,r_{O2}\,\Delta H - K_T A_T\,(T - T_{ag}) + F_i\,\rho\,c_{cal}\,(T_{in} + 273) - F_e\,\rho\,c_{cal}\,(T + 273)}{\rho\,c_{cal}\,V}
$$

7. **Cooling Jacket Energy Balance ($^\circ\text{C/h}$)** — Cooling water flow ($T_{i,ag} = 15^\circ\text{C}$) plus heat transferred from the reactor broth:

$$
\frac{dT_{ag}}{dt} = \frac{F_{ag}\,c_{cal,ag}\,\rho_{ag}\,(T_{i,ag} - T_{ag}) + K_T A_T\,(T - T_{ag})}{V_m\,\rho_{ag}\,c_{cal,ag}}
$$

---

## Core Function Architecture

The simulation is structured into five modular functions that separate physical modeling, numerical solving, sensor delay handling, and feedback control.

### 1. `model(t, vars, Fi, Fe, T_in, cS_in, Fag)` — The Physics Engine
Defines the 7 ordinary differential equations ($\frac{dy}{dt}$) governing the bioreactor dynamics at any continuous instant $t$.
* **Dual Input Handling:** Each of the 5 operating inputs can be passed either as:
  * A **callable function** (`lambda t: ...`), which `model()` evaluates at exact solver time $t$.
  * A **100-element list/array** covering a 1-hour interval, which `model()` indexes using the fractional part of $t$ (`int(np.mod(t, 1) * T_POINT)`).
* **Output:** Returns the instantaneous derivatives `[dV, dcX, dcP, dcS, dcO2, dT, dTag]`.

```python
def model(t, vars, Fi, Fe, T_in, cS_in, Fag):
  V, cX, cP, cS, cO2, T, Tag = vars  # Unpack the 7 current state variables

  # Convert fractional hour (e.g., t = 100.45 -> 0.45) into an array index (0 to 99)
  t_index = np.mod(t, 1)
  t_index = int(t_index * T_POINT)

  # Check whether Fi is a callable function or a 100-element list/array
  if callable(Fi):
    Fi = Fi(t)  # Evaluate continuous function at exact time t
  else:
    Fi = Fi[t_index]  # Look up corresponding sample point in the array
  # (Same callable vs. list check repeats for Fe, T_in, cS_in, and Fag)

dV = Fi - Fe
    dcX = miu_X * cX * cS / (Ks + cS) * np.exp(-Kp * cP) - (Fe / V) * cX
    dcP = miu_P * cX * cS / (Ks1 + cS) * np.exp(-Kp1 * cP) - (Fe / V) * cP
    dcS = (
        -miu_X * cX * cS / (Ks + cS) * np.exp(-Kp * cP) / Rsx
        - miu_P * cX * cS / (Ks1 + cS) * np.exp(-Kp1 * cP) / Rsp
        + (Fi / V) * cS_in
        - (Fe / V) * cS
    )
    dcO2 = Kla * (cst - cO2) - rO2 - (Fe / V) * cO2
    dT = (
        1 / 32 * V * rO2 * deltaH
        - KT * AT * (T - Tag)
        + Fi * ro * ccal * (T_in + 273)
        - Fe * ro * ccal * (T + 273)
    ) / (ro * ccal * V)
    dTag = (Fag * ccalag * roag * (Tiag - Tag) + KT * AT * (T - Tag)) / (
        Vm * roag * ccalag
    )

    return [dV, dcX, dcP, dcS, dcO2, dT, dTag]
```

---

### 2. `solve_step(time, x0, Fi, Fe, T_in, cS_in, Fag, result)` — The 1-Hour Simulator
Advances the simulation forward by a single 1-hour interval `time = [i, i+1]`.
* **Solver Configuration:** Calls `scipy.integrate.solve_ivp` using `method='BDF'` (selected for numerical stability with the stiff dissolved oxygen equation $dc_{O_2}$) evaluated across `np.linspace(i, i+1, T_POINT)`.
* **History Concatenation:** Appends the newly integrated 1-hour trajectory onto the master `result` matrix (dropping the duplicate boundary point at $t = i$ for $i > 0$) and returns the updated `result`.

```python
def solve_step(time, x0, Fi, Fe, T_in, cS_in, Fag, result):
  # Create 100 evenly spaced timestamps inside the 1-hour window [i, i+1]
  t_eval = np.linspace(time[0], time[1], T_POINT)

  # Solve the stiff ODEs over [i, i+1] starting from state x0 using BDF
  sol = scipy.integrate.solve_ivp(
      model, time, x0, args=(Fi, Fe, T_in, cS_in, Fag), t_eval=t_eval, method='BDF'
  )

  # Append new columns to result, dropping index 0 after t=0 to avoid duplicate timestamps
  if time[0] == 0:
    result = np.concatenate((result, sol.y), axis=1)
  else:
    result = np.concatenate((result, sol.y[:, 1:]), axis=1)
  return result
```

---

### 3. `set_point(time, x0)` — Baseline Reference Generator
Runs the full simulation from start to finish under nominal, undisturbed operating conditions ($F_i = 51$, $F_e = 51$, $T_{in} = 25$, $c_{S,in} = 60$, $F_{ag} = 18$).
* **Purpose:** Generates the target trajectory matrix (`result_sp`) used as the reference setpoint for feedback control.
* **Time-Delay Alignment:** Pre-pads the front of the output matrix with `T_DELAY * (T_POINT - 1)` columns of zeros so that timestamps align directly with the delayed plant measurements.


```python
def set_point(time, x0):
  # Pre-pad the front of the array with 3 hours (T_DELAY * 99 columns) of zeros
  result = np.zeros([7, T_DELAY * (T_POINT - 1)])

  # Loop hour-by-hour up to (t_final - T_DELAY)
  for i in range(time[1] - T_DELAY):
    if i == 0:
      x0 = x0
    # Hold all 5 operating inputs at constant nominal values
    Fi = lambda t: 51
    Fe = lambda t: 51
    T_in = lambda t: 25
    cS_in = lambda t: 60
    Fag = lambda t: 18

    # Advance 1 hour and pass the final state as x0 for the next iteration
    result = solve_step([i, i + 1], x0, Fi, Fe, T_in, cS_in, Fag, result)
    x0 = result[:, -1]
  return result
```

---

### 4. `current_output(time, result)` — Delayed Sensor Reader
Extracts the 100-point slice corresponding to simulation step `i` from either `result` or `result_sp`.
* **Mechanism:** Because `result` is pre-padded with 3 hours of zeros at initialization, querying `current_output(i, result)` at hour `i` retrieves the physical tank state from `i - T_DELAY` hours earlier, modeling sensor dead-time without altering the ODEs.

```python
def current_output(time, result):
  # Locate the starting column for step i (each step adds 99 new columns)
  process_time = int(time * (T_POINT - 1))

  # Return a 7x100 slice representing the 100 samples for that 1-hour window
  return result[:, process_time : int((time + 1) * (T_POINT - 1) + 1)]
```

---

### 5. `dynamic_model(time, x0)` — Main Simulation & Control Loop
Coordinates the overall simulation and closed-loop control execution:
1. **Reference Generation:** Calls `set_point(time, x0)` to compute `result_sp`.
2. **Initialization:** Creates the zero-padded `result` matrix to enforce the 3-hour measurement delay.
3. **Piecewise Loop (`for i in range(time[1] - T_DELAY):`):**
   * Reads the delayed process measurements (`V, Cx, Cp, Cs, Co2, T, Tag`) and setpoints (`Vsp, Cxsp, ...`) via `current_output()`.
   * Defines disturbances (e.g., `Fi = lambda t: 51 if t < 100 else 61`) and computes manipulated variable (MV) trajectories for the interval `[i, i+1]`.
   * Calls `solve_step()` to advance the simulation by 1 hour and updates `x0 = result[:, -1]` for the next step.
4. **Output:** Returns `(t, result, result_sp)` for visualization and performance analysis.

```python
def dynamic_model(time, x0):
  # 1. Generate the baseline target trajectories for all 7 states
  result_sp = set_point(time, x0)

  # 2. Initialize the plant history with the same 3-hour zero padding
  result = np.zeros([7, T_DELAY * (T_POINT - 1)])

  for i in range(time[1] - T_DELAY):
    if i == 0:
      x0 = x0

    # 3. Read the 100-point delayed sensor measurements and target setpoints for step i
    V, Cx, Cp, Cs, Co2, T, Tag = current_output(i, result)
    Vsp, Cxsp, Cpsp, Cssp, Co2sp, Tsp, Tagsp = current_output(i, result_sp)

    # 4. Define disturbances or controller outputs for [i, i+1]
    # Currently: step disturbance in Fi from 51 to 61 at t = 100
    Fi = lambda t: 51 if t < 100 else 61
    Fe = lambda t: 51
    T_in = lambda t: 25
    cS_in = lambda t: 60
    Fag = lambda t: 18

    # [Your error calculation & controller transfer function go here,
    #  producing a 100-point array evaluated on t_eval = np.linspace(i, i+1, T_POINT)]

    # 5. Simulate [i, i+1] with the chosen inputs and update x0 for the next hour
    result = solve_step([i, i + 1], x0, Fi, Fe, T_in, cS_in, Fag, result)
    x0 = result[:, -1]

  # 6. Build the matching global time vector and return all trajectories
  t = np.linspace(time[0], time[1], (time[1] - time[0]) * (T_POINT - 1) + 1)
  return t, result, result_sp
```

---

## Data Flow Summary

```text
dynamic_model(time, x0)
 ├── 1. set_point(time, x0)
 │       └── Loops solve_step() ──> model()  [Generates delayed setpoint baseline]
 │
 └── 2. Hour-by-hour control loop (i = 0 to t_final - T_DELAY)
         ├── current_output(i, result)     [Reads delayed plant measurements]
         ├── current_output(i, result_sp)  [Reads target setpoints]
         ├── Controller calculation        [Computes 100-point MV array for [i, i+1]]
         └── solve_step([i, i+1], ...) ──> model()  [Advances plant by 1 hour]
```

---

## Implementation Notes for Controllers

* **Passing Controller Outputs:** Computed manipulated variables over `[i, i+1]` should be formatted as a 100-point array matching `t_eval = np.linspace(i, i+1, T_POINT)` and passed directly into `solve_step()`.
* **Boundary Continuity:** Ensure that the initial value of a manipulated variable at step `[i+1, i+2]` ($t = i+1$) matches its final value from step `[i, i+1]` ($t = i+1$). Discontinuities across step boundaries can introduce steady-state offsets between the controlled variable and its setpoint.



---

## Implementation Notes for Controllers

* **Passing Controller Outputs:** Computed manipulated variables over `[i, i+1]` should be formatted as a 100-point array matching `t_eval = np.linspace(i, i+1, T_POINT)` and passed directly into `solve_step()`.
* **Boundary Continuity:** Ensure that the initial value of a manipulated variable at step `[i+1, i+2]` ($t = i+1$) matches its final value from step `[i, i+1]` ($t = i+1$). Discontinuities across step boundaries can introduce steady-state offsets between the controlled variable and its setpoint.

---

## Final Project Results (Q1–Q7)

**CBE 162 — Fall 2026 | Final Project | Howard Kuo**

The nonlinear seven-state reactor model was used to identify reduced-order input–output transfer functions, design regulatory and feedforward controllers, and evaluate tracking and disturbance rejection. The completed experiments use the supplied plant equations, a measurement delay of 3 model time units (tu), and a closed-loop controller update interval of 1 tu. The assignment disturbance profiles are interpreted using one model time unit per minute; this convention has not been physically validated. The starter-model documentation above uses hours, whereas the result plots and tuning parameters use model time units.

- [Full LaTeX report](main.tex)
- [Python simulation scripts](scripts/)
- [Numerical simulation logs](results/)
- [All graphs](figures/)

### Q1. Control objectives and loop configuration

The control strategy prioritizes liquid inventory and temperature, followed by ethanol concentration. Biomass, residual glucose, dissolved oxygen, and jacket temperature are monitored as secondary process variables.

| Loop | Controlled variable (CV) | Manipulated variable (MV) | Nominal SP |
| :--- | :--- | :--- | :--- |
| FC — Flow/volume control | Reactor volume, $V$ | Outlet flow, $F_e$ | 1000 L |
| TC — Temperature control | Reactor temperature, $T$ | Coolant flow, $F_{ag}$ | 29.5732 °C |
| CC — Concentration feedback | Ethanol concentration, $c_P$ | Inlet flow, $F_i$ | 12.51524 g/L |
| FFC — Feedforward control | Compensates ethanol disturbance | Inlet flow, $F_i$ | 12.51524 g/L |

The main measured disturbances are feed glucose concentration $c_{S,in}$ and inlet temperature $T_{in}$. Inlet flow is also a disturbance to FC when changed independently. The concentration feedback and feedforward controllers are evaluated separately, with FC and TC remaining active.

### Q2. Dynamic model and measurement delay

The full governing ODEs are given above. A physical variable-volume material balance follows from the inventory equation

$$
\frac{d(Vc_i)}{dt}=F_i c_{i,in}-F_e c_i+Vr_i.
$$

Expanding the accumulation term gives

$$
\frac{dc_i}{dt}=r_i+\frac{F_i}{V}c_{i,in}-\frac{F_e}{V}c_i-\frac{c_i}{V}\frac{dV}{dt}.
$$

The supplied nonlinear model omits the final variable-volume correction in its component and reactor-energy balances. The original model was retained for the reported simulations. This approximation is exact for the omitted term when the liquid volume is constant; its effects during volume transients should be evaluated before physical implementation.

The 3-tu measurement delay is represented by

$$
H(s)=e^{-3s}.
$$

The actual reactor state and delayed measured process variable (PV) are distinguished in the controller simulations. The completed scripts use the nominal initial state as the prehistory.

### Q3. Steady-state disturbance sensitivity

With inlet and outlet flows fixed at 51, nonlinear steady-state solutions were computed for independent changes in inlet glucose and temperature.

| Output | Nominal | Glucose: 60 → 40 g/L | Temperature: 25 → 23 °C |
| :--- | ---: | ---: | ---: |
| Biomass (g/L) | 0.905 | 0.944 | 0.752 |
| Ethanol (g/L) | 12.515 | 12.176 | 11.342 |
| Residual glucose (g/L) | 29.739 | 10.455 | 32.687 |
| Dissolved oxygen (mg/L) | 3.107 | 3.037 | 3.439 |
| Reactor temperature (°C) | 29.573 | 29.749 | 27.293 |
| Jacket temperature (°C) | 27.054 | 27.199 | 25.168 |

Centered differences near the nominal operating point were used to compare scaled steady-state sensitivities. A percentage point (pp) represents 0.60 g/L of inlet glucose or a 0.25 °C inlet-temperature interval.

| Output | Glucose gain | Temperature gain | Dominant disturbance |
| :--- | ---: | ---: | :--- |
| Ethanol (%/pp) | +0.0297 | +1.1593 | Temperature |
| Reactor temperature (°C/pp) | −0.0021 | +0.2848 | Temperature |
| Biomass (%/pp) | −0.0509 | +2.2421 | Temperature |
| Residual glucose (%/pp) | +1.9914 | −1.2340 | Glucose |

**Finding:** Inlet temperature has approximately 39 times the local scaled effect of glucose on ethanol concentration. Inlet glucose primarily affects residual substrate. The comparison depends on the chosen input scaling.

![Q3 — Steady-state disturbance sensitivity](Q3-sensitivity.png)

[Simulation code](scripts/Q3.py) · [Numerical results](Q3.log)

### Q4. Flow control (FC)

#### Open-loop identification and PI design

An outlet-flow step of 51 → 52, with inlet flow fixed at 51, produces a volume ramp with slope −1 L/tu. The measured plant is an integrating process:

$$
G_{p,V}(s)=\frac{\Delta V_{\mathrm{meas}}(s)}{\Delta F_e(s)}
=-\frac{e^{-3s}}{s}.
$$

Using pole placement on the delay-free model, with integrating gain $K_{I,V}=-1$ and repeated poles at $-1/\lambda$:

$$
K_c=\frac{2}{K_{I,V}\lambda},\qquad \tau_I=2\lambda.
$$

The four settings were then compared on the nonlinear plant including the measurement delay.

| Tuning time (tu) | Controller gain | Integral time (tu) | Peak volume (L) | Settling within ±1 L (tu) | Peak outlet flow |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | −0.2857 | 14 | 1052.04 | 57 | 70.22 |
| **8** | **−0.2500** | **16** | **1054.38** | **52** | **68.33** |
| 10 | −0.2000 | 20 | 1059.00 | 62 | 66.00 |
| 12 | −0.1667 | 24 | 1063.89 | 77 | 64.59 |

The selected controller is

$$
G_{\mathrm{FC}}(s)=-0.25\left(1+\frac{1}{16s}\right).
$$

#### Closed-loop results

For the inlet-flow disturbance 51 → 61, FC restores volume to 1000 L within 52 tu of the disturbance. A separate +10 L volume setpoint step results in a peak volume of 1017.33 L (7.33 L overshoot) and settling within ±0.2 L in 41 tu.

![Q4 — Volume SP and PV](Q4-disturbance-SP-PV.png)

![Q4 — Outlet-flow manipulated variable](Q4-disturbance-MV.png)

**Finding:** Successful volume regulation alone does not guarantee product quality. The sustained inlet-flow increase reduces steady-state ethanol by 1.759 g/L, raises residual glucose by 4.189 g/L, and lowers temperature by 0.960 °C.

Additional figures: [open-loop step test](Q4-identification.png) · [setpoint tracking SP/PV](Q4-setpoint-SP-PV.png) · [setpoint tracking MV](Q4-setpoint-MV.png) · [uncontrolled states](Q4-uncontrolled.png).

[Simulation code](scripts/Q4.py) · [Numerical results](Q4.log)

### Q5. Temperature control (TC)

With FC active, a coolant-flow step from 18 to 19 and a separate inlet-temperature step from 25 to 26 °C establish the following first-order plus dead-time models:

$$
G_{p,T}(s)=\frac{-0.2014e^{-3s}}{28.66s+1},
\qquad
G_{d,T}(s)=\frac{1.1386e^{-3s}}{28.38s+1}.
$$

Direct synthesis uses the desired closed-loop response

$$
G_{cl}^{\mathrm{des}}(s)=\frac{e^{-3s}}{\lambda_Ts+1}.
$$

With $\lambda_T=9$ tu, the resulting PI settings are

$$
K_c=\frac{28.66}{-0.2014(9+3)}=-11.8587,
\qquad \tau_I=28.66.
$$

$$
G_{\mathrm{TC}}(s)=-11.8587\left(1+\frac{1}{28.66s}\right).
$$

The disturbance profile ramps the inlet temperature from 25 to 35 °C, holds at 35 °C, and returns to 25 °C. FC remains active throughout.

| Metric | +1 °C SP change | Warm-feed disturbance |
| :--- | ---: | ---: |
| Final SP (°C) | 30.5732 | 29.5732 |
| Minimum PV (°C) | 29.5732 | 27.4931 |
| Maximum PV (°C) | 30.5820 | 32.4742 |
| Final PV (°C) | 30.5732 | 29.5731 |
| Settling within ±0.02 °C (tu) | 38 | 237 |
| Peak coolant flow | 18.00 | 88.74 |
| Maximum volume error (L) | 0 | 0 |

![Q5 — Temperature SP and PV during inlet-temperature disturbance](Q5-disturbance-SP-PV.png)

![Q5 — Jacket coolant flow](Q5-disturbance-MV.png)

**Finding:** TC tracks the setpoint with minimal overshoot. The large temperature disturbance produces substantial thermal excursions and requires a peak coolant flow nearly five times nominal. Ethanol ranges from 11.613 to 13.827 g/L during this disturbance, demonstrating the need for independent product control.

Additional figures: [coolant-flow identification](Q5-coolant-fit.png) · [inlet-temperature identification](Q5-feed-fit.png) · [temperature SP tracking](Q5-setpoint-SP-PV.png) · [coolant MV for SP tracking](figures/Q5-setpoint-MV.png).

[Simulation code](scripts/Q5.py) · [Numerical results](Q5.log)

### Q6. Product concentration feedback control (CC)

#### Inverse-response system identification

With FC and TC active, a small inlet-flow step from 51 to 52 produces an initial positive ethanol deviation of 0.02613 g/L followed by a steady-state decrease of 0.13715 g/L. It is characterized by a second-order model containing a right-half-plane zero:

$$
G_{p,C}(s)\approx
\frac{-0.13715(1-9.0896s)e^{-3s}}{(1+6.126s)^2}.
$$

A small inlet-glucose step from 60 to 61 g/L gives the local disturbance model

$$
G_{d,C}(s)\approx\frac{0.007710e^{-3s}}{177.79s^2+12.82s+1}.
$$

![Q6 — Product concentration inverse-response fitting](Q6-fit.png)

#### IMC-based PI tuning

For the nonminimum-phase model, the right-half-plane zero and time delay cannot be canceled safely. Case K IMC-based tuning is used with a PI approximation. Define

$$
L=\lambda_C+\tau_z+\theta.
$$

The PI tuning parameters are

$$
\tau_{I,C}=\tau_1+\tau_2+\frac{\tau_z\theta}{L},
\qquad
K_{c,C}=\frac{\tau_{I,C}}{K_{p,C}L}.
$$

| IMC filter time (tu) | Controller gain | Integral time (tu) | Setpoint IAE | Tail mean disturbance error (g/L) |
| ---: | ---: | ---: | ---: | ---: |
| 30 | −2.23467 | 12.89991 | 7.56010 | 0.00289 |
| **45** | **−1.62578** | **12.72968** | **5.56739** | **0.00104** |
| 60 | −1.27745 | 12.63029 | 6.85259 | 0.00266 |

The selected concentration controller is

$$
G_{\mathrm{CC}}(s)=-1.62578\left(1+\frac{1}{12.72968s}\right).
$$

The negative gain reflects the decrease in steady-state ethanol concentration when inlet flow increases.

#### Five closed-loop scenarios

The periodic glucose profile oscillates between 60 and 85 g/L with period 30 tu. Five separate experiments were performed.

| Scenario | Final SP (g/L) | Final PV (g/L) | Minimum error (g/L) | Maximum error (g/L) | Tail peak-to-peak (g/L) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Small SP: +0.10 g/L | 12.6152 | 12.6144 | −0.1052 | 0.0034 | 0.0025 |
| Large SP: +1.00 g/L | 13.5152 | 13.5048 | −1.0462 | 0.0104 | 0.0257 |
| Glucose disturbance | 12.5152 | 12.5098 | −0.0091 | 0.0672 | 0.0165 |
| Temperature disturbance | 12.5152 | 12.4934 | −1.6963 | 1.1692 | 0.3192 |
| Both disturbances | 12.5152 | 12.4898 | −1.7251 | 1.2378 | 0.3341 |

![Q6 — Product concentration SP and PV for all five cases](Q6c-five-scenarios-SP-PV.png)

![Q6 — Inlet-flow MV for all five cases](Q6c-five-scenarios-MV.png)

**Finding:** CC reduces the mean signed ethanol error caused by the periodic glucose disturbance from 0.07057 to 0.00104 g/L (98.5% reduction). The simultaneous disturbances are the most demanding, since inlet-flow manipulation also affects inventory and heat input.

Additional figures: [identification step tests](figures/Q6-steps.png) · [IMC tuning comparison](Q6b-CC-lambda-sweep.png).

[Simulation code](Q6.py) · [Numerical results](Q6.log)

### Q7. Feedforward control (FFC)

#### Disturbance model

The larger glucose step (60 → 85 g/L) is used to characterize the full disturbance range. The resulting disturbance model is

$$
G_{d,C}(s)\approx\frac{0.004410e^{-3s}}{137.9751s^2+9.9278s+1}.
$$

The ideal feedforward controller would be

$$
G_{\mathrm{FFC,ideal}}(s)=-\frac{G_{d,C}(s)}{G_{p,C}(s)}.
$$

Direct inversion of the right-half-plane zero would introduce an unstable pole. Instead, a stable, strictly proper approximation is designed to match the ideal DC gain and complex response at the principal glucose-disturbance frequency

$$
\omega_0=\frac{2\pi}{30}\;\mathrm{rad/tu}.
$$

$$
G_{\mathrm{FFC}}(s)=
\frac{b_2s^2+b_1s+b_0}{(1+\tau_fs)^3}.
$$

The filter-time sweep identified $\tau_f=3$ tu as the lowest-IAE dynamic design for the specified glucose disturbance. The selected controller is

$$
G_{\mathrm{FFC}}(s)=
\frac{0.804376s^2+0.054961s+0.032153}
{27s^3+27s^2+9s+1}.
$$

All poles lie at $-1/3$, giving a stable and strictly proper filter.

![Q7 — Dynamic feedforward tuning comparison](Q7b-feedforward-tuning.png)

#### Nonlinear control performance

The integral absolute error (IAE) is evaluated over the disturbance test interval:

$$
\mathrm{IAE}=\int_{20}^{320}|c_{P,\mathrm{meas}}(t)-c_{P,sp}(t)|\,dt.
$$

FC and TC are active for every configuration in the following comparison.

| Disturbance | Product controller | IAE (g/L·tu) | Tail mean error (g/L) | Peak absolute volume error (L) | Peak absolute temperature error (°C) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Glucose | None | 20.3861 | 0.07057 | 0.000 | 0.0056 |
| Glucose | Feedback CC | **4.5019** | **0.00104** | 0.5847 | 0.0994 |
| Glucose | Feedforward FFC | 4.7303 | 0.01518 | 2.2492 | 0.6404 |
| Both | None | 119.8321 | 0.06377 | 0.000 | 2.9010 |
| Both | Feedback CC | 146.4495 | 0.06567 | 14.7740 | 4.0222 |
| Both | Feedforward FFC | **117.0175** | **0.00822** | 2.2492 | 3.2694 |

![Q7 — Ethanol disturbance rejection, feedback versus feedforward](Q7c-product-response.png)

![Q7 — Inlet-flow comparison](Q7c-inlet-flow.png)

**Critical findings:**

- For glucose alone, FFC reduces IAE by **76.8%** versus no product controller. CC nevertheless gives smaller mean error and smaller volume and temperature excursions than FFC.
- For simultaneous glucose and temperature disturbances, FFC reduces IAE by **20.1%** relative to CC and reduces peak volume error from 14.77 to 2.25 L.
- Relative to FC+TC without a product controller, FFC improves simultaneous-disturbance IAE by only 2.35%. Its peak temperature deviation is larger than that of FC+TC alone.
- The feedforward design compensates the measured substrate disturbance, not the inlet-temperature disturbance. Model mismatch and the large thermal disturbance limit achievable cancellation.

Additional figure: [small- and large-step disturbance identification](figures/Q7a-disturbance-identification.png).

[Simulation code](Q7.py) · [Numerical results](Q7.log)

---

## Final controller parameters and conclusions

| Controller | Method | MV | $K_c$ | $\tau_I$ (tu) |
| :--- | :--- | :--- | ---: | ---: |
| FC | Pole placement | Outlet flow | −0.25000 | 16.00 |
| TC | Direct synthesis | Coolant flow | −11.85870 | 28.66 |
| CC | IMC-based PI | Inlet flow | −1.62578 | 12.72968 |
| FFC | Stable frequency-matched approximation | Inlet flow | — | — |

The reactor model highlights the importance of hierarchical control, nonminimum-phase dynamics, disturbance measurement, and multivariable interactions. FC and TC should remain the primary regulatory loops. CC performs well for modest product disturbances, while glucose feedforward compensation is less disruptive than the tested CC during simultaneous disturbances. The results are simulation findings, not verified physical safety limits. Coolant capacity, actuator limits, physical time units, variable-volume balance corrections, and a coordinated feedback/feedforward design require further validation.



