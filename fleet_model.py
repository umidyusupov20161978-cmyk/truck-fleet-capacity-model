"""Scenario model of truck fleet capacity (Tables 3-7 and Figures 1-2 of the paper).

Units: km, h, min, t, thousand m3 for monthly volumes, million m3 for annual ones.
"""
import json
from pathlib import Path

import numpy as np

IN = json.loads((Path(__file__).parent / "inputs.json").read_text(encoding="utf-8"))
T1, T4, NORM, S24 = (IN[k] for k in ("table1_2023", "table4_2023_jan_aug", "plan_norms_2024", "schedule_2024"))
arr = lambda x: np.array(x, float)

N23, A, U = arr(T1["trucks"]), arr(T1["availability"]), arr(T1["utilisation"])
H, L0, v, Y = (arr(T1[k]) for k in ("working_hours_per_truck_year", "distance_km", "speed_kmh",
                                    "output_thousand_m3_per_truck_year"))
VOL, WORK, DIST, TKMH = (arr(T4[k]) for k in ("volume_thousand_m3", "haulage_work_thousand_t_km",
                                              "mean_distance_km", "t_km_per_worked_truck_hour"))
AVM = arr(IN["table2_availability_2023_jan_aug"])
AVR = AVM / AVM.mean(1, keepdims=True)              # monthly availability / its mean
PLAN, LIMIT = IN["plan_million_m3"], IN["limit_drilling_blasting_million_m3"]
CONST, C24 = arr(S24["trucks_constant_classes"]), arr(S24["trucks_class_III_by_month"])
DAYS23 = np.array([31, 28, 31, 30, 31, 30, 31, 31])
DAYS24 = np.array([31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
M, SEED = 20000, 2026
SD = dict(sd_speed=0.05, sd_cycle=0.03, sd_hours=0.03)

TONNES = WORK / DIST
RHO = TONNES.sum() / VOL.sum()                      # density of rock in place, t/m3
Q = arr(IN["payload_t"]) / RHO                      # volume per trip, m3
CYCLE = 60 * H * Q / (1000 * Y)                     # calibrated cycle time, min
CLASS_OUT = N23 * Y                                 # weights of the class distances
L_FLEET = WORK.sum() / TONNES.sum()


def class_mean(L):
    return (CLASS_OUT * L).sum() / CLASS_OUT.sum()


def variants():
    shift, factor = class_mean(L0) - L_FLEET, L_FLEET / class_mean(L0)
    v2 = L0.copy()
    v2[3] = (L_FLEET * CLASS_OUT.sum() - (CLASS_OUT * L0)[:3].sum()) / CLASS_OUT[3]
    return {1: L0.copy(), 2: v2, 3: L0 - shift, 4: L0 * factor}, shift, factor


VAR, SHIFT, FACTOR = variants()


def tau(k):
    return CYCLE - 120 * VAR[k] / v


def fleet(n=0):
    """Mean 2024 fleet with n additional class III trucks from March (10 of 12 months)."""
    return np.append(CONST, C24.mean() + n * 10 / 12)


def capacity(L, k=2, n=0, extra=0.0, exponent=0.0, trucks=None):
    """Equation (1). L is a common distance or an array of four class distances."""
    vv = v * (L / VAR[k]) ** exponent
    N = fleet(n) if trucks is None else trucks
    return (60 * N * H * Q / (120 * L / vv + tau(k) + extra)).sum() / 1e6


def bisect(f, a, b, steps=50):
    up = f(a) > 0
    for _ in range(steps):
        m = (a + b) / 2
        a, b = (m, b) if (f(m) > 0) == up else (a, m)
    return (a + b) / 2


def hindcast(k=2):
    """In-sample monthly volume, thousand m3."""
    out = []
    for m in range(8):
        h = 24 * DAYS23[m] * A * AVR[:, m] * U
        L = VAR[k] * DIST[m] / class_mean(VAR[k])
        out.append((60 * N23 * h * Q / (120 * L / v + tau(k))).sum() / 1000)
    return np.array(out)


def simulate_years(L, k=2, n=0, sd_speed=0.05, sd_cycle=0.03, sd_hours=0.03, residual=True,
                   recalibrate=True, delay=0, months=range(8), seed=SEED, runs=M):
    """Algorithm 1, function year(): annual capacity of `runs` simulated years, million m3."""
    pool = np.array(list(months))
    res = VOL / hindcast(k)
    res = res[pool] / res[pool].mean()              # mean of 1
    g = np.random.default_rng(seed)
    i, j = g.integers(0, len(pool), (runs, 12)), g.integers(0, len(pool), (runs, 12))
    avail = AVR[:, pool].T[i]                       # runs x 12 x 4
    dist = L * (DIST[pool] / DIST[pool].mean())[i]  # runs x 12
    e = res[j] if residual else np.ones((runs, 12))
    c = np.array([C24[max(0, m - delay)] for m in range(12)]) + n * (np.arange(12) >= 2)
    N = np.column_stack([np.tile(CONST, (12, 1)), c])          # 12 x 4
    f_speed = 1 + sd_speed * g.standard_normal(runs)           # one draw per year and factor
    f_cycle = 1 + sd_cycle * g.standard_normal(runs)
    f_hours = 1 + sd_hours * g.standard_normal(runs)
    vv = v * f_speed[:, None]
    t = CYCLE - 120 * VAR[k] / vv if recalibrate else np.broadcast_to(tau(k), (runs, 4))
    cyc = (120 * dist[:, :, None] / vv[:, None, :] + t[:, None, :]) * f_cycle[:, None, None]
    hours = H * (DAYS24 / 366)[None, :, None] * avail
    month = (60 * N * hours * Q / cyc).sum(2) * e
    return month.sum(1) * f_hours / 1e6


def chance(L, plan=PLAN, **kw):
    return (simulate_years(L, **kw) >= plan).mean()


def trigger(level=0.8, **kw):
    """Largest distance at which the chance is at least `level` (same draws at every distance)."""
    return bisect(lambda L: chance(L, **kw) - level, 1.7, 3.2, 14)


def trucks_central(L, k=2, plan=PLAN, **kw):
    b = capacity(L, k, **kw)
    return max(0.0, (plan - b) / (capacity(L, k, 1, **kw) - b))


def trucks_chance(L, level=0.8, **kw):
    n = 0
    while chance(L, n=n, **kw) < level:
        n += 1
    return n


def regret(r, k=2, lo=2.1, hi=3.0, plan=PLAN, cap_output=None, extra=0.0, nmax=40):
    """Maximum regret for n = 0..nmax on a grid of 0.01 km."""
    Ls = np.round(np.arange(lo, hi + 0.001, 0.01), 2)
    V = np.array([[capacity(L, k, n, extra) for L in Ls] for n in range(nmax + 1)])
    added = V - V[0]
    if cap_output is None:
        loss = np.where(V < plan, r * (plan - V), np.minimum(added, V - plan))
    else:                                           # output cannot exceed cap_output < plan
        loss = r * (plan - np.minimum(V, cap_output)) + np.where(V > cap_output, np.minimum(added, V - cap_output), 0)
    return (loss - loss.min(0)).max(1)
