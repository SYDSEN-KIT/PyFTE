"""
main_proxel_compare_weibull.py – Fair comparison of DES and Proxel, both using Weibull failures.

Both methods use the same Weibull failure distributions (shape=2, scale matched to exponential MTTF)
and the same exponential repair distributions (mean = original repair_time).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
import math
import tracemalloc
from scipy.stats import weibull_min, expon
from scipy.special import gamma

# --- Components (existing) ---
from components.event import Event, extract_event_number
from components.gate import Gate
from components.fault_tree import FaultTree, print_fault_tree
from components.cutset import extract_cut_sets, get_minimal_cut_sets, build_boolean_expression
from components.truth_table import generate_truth_table_from_expression
from components.validate import validate_truth_tables
from components.critical_rank import calculate_importance_factors
from components.proxel_sim import BasicEvent, proxel_system

# ============================
# 1) Build Fault Tree (same as before)
# ============================
topEvent = Event('Top Event')
or0 = Gate('OR', parent=topEvent)

intermediateEvent1 = Event('Intermediate Event 1', parent=or0)
intermediateEvent2 = Event('Intermediate Event 2', parent=or0)

or1 = Gate('OR', parent=intermediateEvent1)
Event('Basic Event 1', parent=or1)
Event('Basic Event 2', parent=or1)

intermediateEvent3 = Event('Intermediate Event 3', parent=or1)
or2 = Gate('OR', parent=intermediateEvent3)
intermediateEvent4 = Event('Intermediate Event 4', parent=or2)
intermediateEvent5 = Event('Intermediate Event 5', parent=or2)
or3 = Gate('OR', parent=intermediateEvent4)

for i in range(5, 17):
    Event(f'Basic Event {i}', parent=or3)

and1 = Gate('AND', parent=intermediateEvent5)
Event('Basic Event 3', parent=and1)
Event('Basic Event 4', parent=and1)

or4 = Gate('OR', parent=intermediateEvent2)
Event('Basic Event 17', parent=or4)
Event('Basic Event 18', parent=or4)

print("\nOriginal Fault Tree Structure:")
print_fault_tree(topEvent)

# Truth table and minimal cut sets
tree_original = FaultTree(topEvent)
truth_table_original = tree_original.generate_truth_table()
tt_simple = truth_table_original.copy()
column_mapping = {name: extract_event_number(name) for name in tt_simple.columns}
column_mapping["Top Event"] = "TE"
tt_simple.rename(columns=column_mapping, inplace=True)
sorted_cols = sorted([c for c in tt_simple.columns if c != "TE"], key=lambda x: int(x)) + ["TE"]
tt_simple = tt_simple[sorted_cols]
tt_simple.to_csv("output/truth_table_originalFT.txt", sep=" ", index=False)

cut_sets = extract_cut_sets(tt_simple)
minimal_cut_sets = get_minimal_cut_sets(cut_sets)
boolean_expression = build_boolean_expression(minimal_cut_sets)

# Convert minimal cut sets to BE format (e.g., 'BE14')
minimal_cut_sets_BE = [[f"BE{be}" for be in cut] for cut in minimal_cut_sets]

print("\nMinimal Cut Sets:")
for mcs in minimal_cut_sets_BE:
    print(sorted(mcs))

# ============================
# 2) Input parameters
# ============================
T_mission = 10000   # hours
N_SIM = 3000        # replications for DES

# Original exponential failure rates (per hour)
failure_rates_exp = {
    'BE1':1e-7, 'BE2':2e-7,
    'BE3':8e-7, 'BE4':8e-7,
    'BE5':8.46e-6, 'BE6':4.9e-6,
    'BE7':3e-7, 'BE8':1.3e-6,
    'BE9':8.8e-6, 'BE10':1.115e-5,
    'BE11':1.487e-5,'BE12':1.01e-6,
    'BE13':2.1e-7,'BE14':5.2e-7,
    'BE15':7.29e-6,'BE16':5.7e-6,
    'BE17':1e-7,'BE18':2e-7
}

# Multiply to make events more frequent (faster demonstration)
x = 100
failure_rates = {k: v*x for k, v in failure_rates_exp.items()}

repair_times = {
    'BE1': 4,   'BE2': 4,
    'BE3': 10,  'BE4': 10,
    'BE5': 24,  'BE6': 24,
    'BE7': 24,  'BE8': 8,
    'BE9': 8,   'BE10': 48,
    'BE11': 48, 'BE12': 24,
    'BE13': 24, 'BE14': 12,
    'BE15': 48, 'BE16': 48,
    'BE17': 4,  'BE18': 4,
}

# ============================
# 3) Weibull parameters (shape=2, scale adjusted to match exponential MTTF)
# ============================
k_shape = 2.0
gamma_factor = gamma(1.0 + 1.0/k_shape)   # gamma(1.5) = sqrt(pi)/2 ≈ 0.8862269255

# For each BE: scale = MTTF_exp / gamma_factor
weibull_scales = {}
mttf_exp_dict = {}
for be, lam in failure_rates.items():
    mttf_exp = 1.0 / lam
    mttf_exp_dict[be] = mttf_exp
    weibull_scales[be] = mttf_exp / gamma_factor

print("\nWeibull parameters (shape=2):")
for be in failure_rates:
    print(f"  {be}: scale = {weibull_scales[be]:.3e} h, mean = {mttf_exp_dict[be]:.3e} h")

# ============================
# 4) Custom DES function using Weibull failures (exponential repair)
# ============================
def simulate_reliability_weibull(minimal_cut_sets, failure_rates, repair_times,
                                 weibull_scales, k_shape, T, dt, N_SIM, rng_seed=123):
    """
    Discrete‑event simulation with Weibull failure times and exponential repair.
    Returns dict similar to the original simulate_reliability.
    """
    rng = np.random.default_rng(rng_seed)
    time_grid = np.arange(0, T + dt, dt)
    Nt = len(time_grid)
    be_list = sorted(failure_rates.keys(), key=lambda x: int(x[2:]))
    
    # Precompute Weibull scale for each BE
    scales = [weibull_scales[be] for be in be_list]
    
    # Storage for BE timelines
    be_states = {be: np.zeros((N_SIM, Nt), dtype=bool) for be in be_list}
    
    # Simulate each replication
    for s in range(N_SIM):
        for idx, be in enumerate(be_list):
            lam = failure_rates[be]          # not used directly, kept for compatibility
            rep = repair_times[be]
            scale = scales[idx]
            # Generate Weibull failure times (scale = scale, shape = k_shape)
            # We use event‑based simulation within the replication
            t = 0.0
            down = np.zeros(Nt, dtype=bool)
            while t < T:
                # Sample time to next failure from Weibull
                ttf = rng.weibull(k_shape) * scale   # weibull_min.rvs(k_shape, scale=scale)
                t += ttf
                if t >= T:
                    break
                # Failure occurs at t
                down_start = t
                # Repair duration (exponential with mean = rep)
                repair_dur = rng.exponential(rep)
                t = down_start + repair_dur
                down_end = min(t, T)
                # Mark down interval
                idx_start = int(down_start / dt)
                idx_end = int(np.ceil(down_end / dt))
                down[idx_start:idx_end] = True
            be_states[be][s, :] = down
    
    # Compute top event timelines
    top_event_states = np.zeros((N_SIM, Nt), dtype=bool)
    for s in range(N_SIM):
        te = np.zeros(Nt, dtype=bool)
        for cut in minimal_cut_sets:
            cut_mask = np.logical_and.reduce([be_states[be][s, :] for be in cut])
            te |= cut_mask
        top_event_states[s, :] = te
    
    # Availability and reliability (pointwise)
    A_t = 1.0 - top_event_states.mean(axis=0)
    ever_failed = np.logical_or.accumulate(top_event_states, axis=1)
    R_t = 1.0 - ever_failed.mean(axis=0)
    
    # Wilson CI for A(t)
    z = 1.959963984540054
    N = float(N_SIM)
    denom = 1.0 + (z**2) / N
    center = (A_t + (z**2) / (2.0 * N)) / denom
    half = z * np.sqrt((A_t * (1.0 - A_t) / N) + (z**2) / (4.0 * N**2)) / denom
    A_lo = np.clip(center - half, 0.0, 1.0)
    A_hi = np.clip(center + half, 0.0, 1.0)
    
    # System unavailability (mean over time and replications)
    sys_unavail_mean = top_event_states.mean()
    sys_unavail_ci = np.percentile(top_event_states.mean(axis=1), [2.5, 97.5])
    
    # Simplified system stats (MTTF, MTTR) – not essential for comparison
    system_stats = {
        'Unavailability': sys_unavail_mean,
        'MTTF_sim': np.nan,
        'MTTR_sim': np.nan,
    }
    
    return {
        'time_grid': time_grid,
        'availability_time_series': A_t,
        'availability_time_low': A_lo,
        'availability_time_high': A_hi,
        'reliability_time_series': R_t,
        'system_unavailability_mean': sys_unavail_mean,
        'system_unavailability_ci': sys_unavail_ci,
        'system_stats': system_stats,
        'top_event_states': top_event_states,
    }

# ============================
# 5) DES simulation with Weibull failures
# ============================
print("\n" + "="*50)
print("DES SIMULATION (Weibull failures, exponential repair)")
print("="*50)

def measure_peak_memory(func, *args, **kwargs):
    tracemalloc.start()
    result = func(*args, **kwargs)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, peak / 1e6

dt = 1.0
t_start = time.time()
res_des_weibull, des_peak_mem = measure_peak_memory(
    simulate_reliability_weibull,
    minimal_cut_sets_BE,
    failure_rates,
    repair_times,
    weibull_scales,
    k_shape,
    T_mission,
    dt,
    N_SIM,
    123
)
t_des = time.time() - t_start
print(f"DES (Weibull) finished in {t_des:.2f} s, peak memory {des_peak_mem:.2f} MB")
des_mean_unav = res_des_weibull['system_unavailability_mean']
print(f"DES mean unavailability: {des_mean_unav:.6g}")

# ============================
# 6) Proxel simulation with Weibull failures
# ============================
print("\n" + "="*50)
print("PROXEL SIMULATION (Weibull failures, exponential repair)")
print("="*50)

# Define BasicEvent objects with Weibull failure and exponential repair
belist_weibull = {}
for i in range(1, 19):
    be_name = f"BE{i}"
    scale = weibull_scales[be_name]
    mu = 1.0 / repair_times[be_name]
    be = BasicEvent(
        states=['OK', 'F'],
        G=[[None, 1], [1, None]],
        dist=['weibull', 'exp'],
        param=[(k_shape, scale), (mu,)]
    )
    belist_weibull[be_name] = be

dt_proxel = 1.0
tol = 1e-9
t_start = time.time()
prox_res_weibull, prox_peak_mem = measure_peak_memory(
    proxel_system,
    belist_weibull,
    minimal_cut_sets_BE,
    T_mission,
    dt_proxel,
    tol
)
t_prox = time.time() - t_start
print(f"Proxel (Weibull) finished in {t_prox:.2f} s, peak memory {prox_peak_mem:.2f} MB")
prox_mean_unav = np.trapz(prox_res_weibull['system_unavailability'], dx=dt_proxel) / T_mission
print(f"Proxel mean unavailability: {prox_mean_unav:.6g}")

# ============================
# 7) Comparison Metrics
# ============================
print("\n" + "="*50)
print("COMPARISON: DES (Weibull) vs Proxel (Weibull)")
print("="*50)

# Relative error (using DES as reference)
rel_err = abs(prox_mean_unav - des_mean_unav) / des_mean_unav if des_mean_unav > 0 else np.inf

# DES per‑simulation unavailability for CV
down_des = res_des_weibull["top_event_states"]
per_sim_unav = down_des.mean(axis=1)
des_var = per_sim_unav.var(ddof=1) / N_SIM
des_cv = np.sqrt(des_var) / des_mean_unav if des_mean_unav > 0 else np.inf

# Array‑based memory
des_array_mem = down_des.nbytes / 1e6
be_unav = prox_res_weibull['be_unavailability']
be_mem = sum(arr.nbytes for arr in be_unav.values())
sys_mem = prox_res_weibull['system_unavailability'].nbytes
time_mem = prox_res_weibull['time_grid'].nbytes
prox_array_mem = (be_mem + sys_mem + time_mem) / 1e6

print("\n{:<35} {:<18} {:<18}".format("Metric", "DES (Weibull)", "Proxel (Weibull)"))
print("-"*70)
print("{:<35} {:<18.2f} {:<18.2f}".format("Runtime (s)", t_des, t_prox))
print("{:<35} {:<18.2f} {:<18.2f}".format("Peak Memory (MB) (tracemalloc)", des_peak_mem, prox_peak_mem))
print("{:<35} {:<18.2f} {:<18.2f}".format("Array Memory (MB) (nbytes)", des_array_mem, prox_array_mem))
print("{:<35} {:<18.6f} {:<18.6f}".format("Mean Unavailability", des_mean_unav, prox_mean_unav))
print("{:<35} {:<18} {:<18.6f}".format("Relative Error (proxel vs DES)", "reference", rel_err))
print("{:<35} {:<18.6f} {:<18}".format("Coefficient of Variation (DES)", des_cv, "N/A"))

# ============================
# 8) Plot: System Unavailability over Time
# ============================
plt.figure(figsize=(10,6))
plt.plot(res_des_weibull["time_grid"], 1.0 - res_des_weibull["availability_time_series"],
         label='DES (Weibull failures)', linewidth=2)
plt.plot(prox_res_weibull['time_grid'], prox_res_weibull['system_unavailability'],
         '--', label='Proxel (Weibull failures)', linewidth=2)
plt.fill_between(res_des_weibull["time_grid"],
                 1.0 - res_des_weibull["availability_time_high"],
                 1.0 - res_des_weibull["availability_time_low"],
                 alpha=0.2, label='DES 95% CI')
plt.xlabel('Time (hours)')
plt.ylabel('System Unavailability')
plt.title('DES vs Proxel – Both with Weibull Failures (shape=2)')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('output/unavailability_both_weibull.png', dpi=600)
plt.show()

# ============================
# 9) Cumulative Availability Comparison
# ============================
down_des = res_des_weibull["top_event_states"]
N_sim, Nt = down_des.shape
time_grid_des = res_des_weibull["time_grid"]
cum_down_frac = down_des.cumsum(axis=1) / np.arange(1, Nt+1).reshape(1, -1)
A_cum_sim = 1.0 - cum_down_frac
A_cum_mean_des = A_cum_sim.mean(axis=0)
A_cum_std = A_cum_sim.std(axis=0, ddof=1)
A_cum_se = A_cum_std / np.sqrt(N_sim)
margin = 1.96 * A_cum_se
ci_lower = A_cum_mean_des - margin
ci_upper = A_cum_mean_des + margin

avail_prox = 1.0 - np.array(prox_res_weibull['system_unavailability'])
cum_avail_prox = np.cumsum(avail_prox) / (np.arange(1, len(avail_prox)+1))

plt.figure(figsize=(10,6), dpi=600)
plt.plot(time_grid_des, A_cum_mean_des, linewidth=2, label='DES (Weibull failures)')
plt.fill_between(time_grid_des, ci_lower, ci_upper, alpha=0.2, label='95% CI (DES)')
plt.plot(prox_res_weibull['time_grid'], cum_avail_prox, '--', linewidth=2,
         label='Proxel (Weibull failures)')
plt.xlabel('Time (hours)')
plt.ylabel('Cumulative Availability')
plt.title('Cumulative Availability: DES vs Proxel (Both Weibull)')
plt.legend()
plt.grid(alpha=0.3)
plt.ylim(0.99, 1.00)
plt.xlim(0, T_mission)
plt.tight_layout()
plt.savefig('output/cumulative_both_weibull.png', dpi=600)
plt.show()

print("\nBoth methods now use the same Weibull failure distributions (shape=2).")
print("The proxel simulation is deterministic and avoids sampling variance.")
print("The DES result includes a confidence band due to random sampling.")