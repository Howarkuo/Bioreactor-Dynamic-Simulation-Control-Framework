# Bioreactor Dynamic Simulation & Control Framework

This repository/notebook (`sf_bioc_with_guide.ipynb`) models a 7-state continuous/fed-batch bioreactor system using piecewise numerical integration (`scipy.integrate.solve_ivp`) with a built-in measurement time delay (`T_DELAY = 3` hours) and a 1-hour control interval (`T_POINT = 100` samples per hour).

---

## System Overview

The bioreactor tracks 7 state variables:
1. $V$ — Liquid volume
2. $c_X$ — Biomass concentration
3. $c_P$ — Product concentration
4. $c_S$ — Substrate concentration
5. $c_{O_2}$ — Dissolved oxygen concentration
6. $T$ — Reactor temperature
7. $T_{ag}$ — Cooling jacket / agitator temperature

These states are driven by 5 operating inputs (disturbances or manipulated variables):
* $F_i$ — Inlet flow rate
* $F_e$ — Outlet (effluent) flow rate
* $T_{in}$ — Inlet feed temperature
* $c_{S,in}$ — Inlet substrate concentration
* $F_{ag}$ — Cooling/agitator flow rate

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
