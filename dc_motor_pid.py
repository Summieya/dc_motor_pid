"""
DC Motor Speed Control — PID Design & Tuning
----------------------------------------------
Plant derived from first-principles DC motor equations:
  Electrical: L di/dt + R i = V - Ke*w
  Mechanical: J dw/dt + b w = Kt i

Transfer function: G(s) = Kt / [ (Js+b)(Ls+R) + Kt*Ke ]

Standard textbook motor parameters used here (typical small DC motor):
  J  = 0.01   kg.m^2   (rotor inertia)
  b  = 0.1    N.m.s    (viscous friction)
  Kt = 0.01   N.m/A    (torque constant)
  Ke = 0.01   V.s/rad  (back-EMF constant)
  R  = 1      Ohm      (armature resistance)
  L  = 0.5    H        (armature inductance)
"""

import control as ct
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. Build the plant transfer function from physical params
# ---------------------------------------------------------
J, b, Kt, Ke, R, L = 0.01, 0.1, 0.01, 0.01, 1.0, 0.5

num = [Kt]
# (Js+b)(Ls+R) + Kt*Ke  -->  expand manually
# (Js+b)(Ls+R) = JL s^2 + (JR + bL) s + bR
den = [J*L, J*R + b*L, b*R + Kt*Ke]

G = ct.tf(num, den)
print("Plant transfer function G(s):")
print(G)

poles = ct.poles(G)
wn, zeta = [], []
for p in poles:
    wn.append(abs(p))
print(f"\nOpen-loop poles: {poles}")
print(f"Open-loop DC gain: {ct.dcgain(G):.4f}  (this is the steady-state speed per volt)")

# ---------------------------------------------------------
# 2. Open-loop (uncontrolled) step response
# ---------------------------------------------------------
t_open, y_open = ct.step_response(G, T=np.linspace(0, 3, 3000))

# ---------------------------------------------------------
# 3. Closed-loop with unity feedback for different controllers
# ---------------------------------------------------------
def closed_loop(Kp=0, Ki=0, Kd=0):
    s = ct.tf('s')
    C = Kp + Ki/s + Kd*s
    L_open = C * G
    T_cl = ct.feedback(L_open, 1)
    return T_cl

# Controller gain sets (hand-tuned by the process described above)
controllers = {
    "P only":   dict(Kp=40, Ki=0,   Kd=0),
    "PI":       dict(Kp=40, Ki=60,  Kd=0),
    "PID":      dict(Kp=40, Ki=60,  Kd=2),
}

results = {}
t_sim = np.linspace(0, 2, 4000)
for name, gains in controllers.items():
    T_cl = closed_loop(**gains)
    t, y = ct.step_response(T_cl, T=t_sim)
    results[name] = (t, y, T_cl)

# ---------------------------------------------------------
# 4. Compute performance metrics (overshoot, settling time, ss error)
# ---------------------------------------------------------
def metrics(t, y, ref=1.0):
    y_final = y[-1]
    overshoot = max(0.0, (max(y) - y_final) / y_final * 100) if y_final != 0 else 0
    # settling time: last time |y - y_final| exceeds 2% band
    band = 0.02 * abs(y_final)
    outside = np.where(np.abs(y - y_final) > band)[0]
    t_settle = t[outside[-1]] if len(outside) > 0 else t[0]
    ss_error = (ref - y_final) / ref * 100
    # rise time 10%-90%
    try:
        t10 = t[np.where(y >= 0.1*y_final)[0][0]]
        t90 = t[np.where(y >= 0.9*y_final)[0][0]]
        t_rise = t90 - t10
    except IndexError:
        t_rise = np.nan
    return overshoot, t_settle, ss_error, t_rise

print("\n" + "="*70)
print(f"{'Controller':<10} {'Overshoot %':>12} {'Settling Time(s)':>18} {'SS Error %':>12} {'Rise Time(s)':>13}")
print("="*70)
summary = {}
for name, (t, y, _) in results.items():
    os_, ts, sse, tr = metrics(t, y)
    summary[name] = (os_, ts, sse, tr)
    print(f"{name:<10} {os_:>12.2f} {ts:>18.3f} {sse:>12.2f} {tr:>13.3f}")

# Open-loop steady state error for reference
y_open_final = y_open[-1]
print(f"\nOpen-loop (uncontrolled, step input=1) steady-state value: {y_open_final:.4f} "
      f"-> steady-state error = {(1-y_open_final)*100:.1f}% (no feedback, so this never goes away)")

# ---------------------------------------------------------
# 5. Plot 1: Open-loop uncontrolled response
# ---------------------------------------------------------
plt.figure(figsize=(8,5))
plt.plot(t_open, y_open, linewidth=2, color='#d62728')
plt.axhline(1.0, color='gray', linestyle='--', linewidth=1, label='Reference (setpoint)')
plt.title('Open-Loop (Uncontrolled) Step Response — DC Motor Speed')
plt.xlabel('Time (s)')
plt.ylabel('Speed (normalized)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('1_open_loop_response.png', dpi=150)
plt.close()

# ---------------------------------------------------------
# 6. Plot 2: P vs PI vs PID comparison
# ---------------------------------------------------------
plt.figure(figsize=(9,6))
colors = {'P only': '#ff7f0e', 'PI': '#2ca02c', 'PID': '#1f77b4'}
for name, (t, y, _) in results.items():
    plt.plot(t, y, linewidth=2, label=name, color=colors[name])
plt.axhline(1.0, color='gray', linestyle='--', linewidth=1, label='Reference')
plt.title('Closed-Loop Step Response: P vs PI vs PID Tuning')
plt.xlabel('Time (s)')
plt.ylabel('Speed (normalized)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('2_pid_comparison.png', dpi=150)
plt.close()

# ---------------------------------------------------------
# 7. Plot 3: Bar chart of overshoot & settling time comparison
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11,4.5))
names = list(summary.keys())
os_vals = [summary[n][0] for n in names]
ts_vals = [summary[n][1] for n in names]

axes[0].bar(names, os_vals, color=[colors[n] for n in names])
axes[0].set_title('Percent Overshoot')
axes[0].set_ylabel('%')
axes[0].grid(alpha=0.3, axis='y')

axes[1].bar(names, ts_vals, color=[colors[n] for n in names])
axes[1].set_title('Settling Time (2% band)')
axes[1].set_ylabel('seconds')
axes[1].grid(alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('3_metrics_comparison.png', dpi=150)
plt.close()

print("\nPlots saved: 1_open_loop_response.png, 2_pid_comparison.png, 3_metrics_comparison.png")
