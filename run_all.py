"""Prints every number of the paper that comes from the model and writes grid_results.csv."""
import csv

import numpy as np

import fleet_model as fm
from fleet_model import *  # noqa: F403

np.set_printoptions(suppress=True, precision=4, linewidth=150)
pc = lambda x: f"{100 * x:.1f}%"

print("== Data checks (Sections 2.1, 3.1)")
print("density", round(RHO, 4), "t/m3; volume per trip", Q)
print("fleet mean distance", round(L_FLEET, 4), "km; weighted class mean", round(class_mean(L0), 4), "km")
s = CLASS_OUT.sum() / 1000
print("class outputs", round(s, 3), "million m3;", f"x 243/366 = {s*243/366:.3f}, {pc(s*243/366/(VOL.sum()/1000)-1)}; x 243/365 = {s*243/365:.3f}, {pc(s*243/365/(VOL.sum()/1000)-1)}")
print("H / (8784 A U)", H / (8784 * A * U), " H / (8760 A U)", H / (8760 * A * U))
print("shift", round(SHIFT, 4), "km; factor", round(FACTOR, 4), "; class III distance in variant 2", round(VAR[2][3], 4), "km")
for k in VAR:
    print("variant", k, "distances", VAR[k], "mean", round(class_mean(VAR[k]), 4))

print("\n== Table 3, terminal time, min")
for k in VAR:
    print("variant", k, tau(k).round(2))
n_ = {k: arr(NORM[k]) for k in NORM}
print("plan norms", (60 * n_["working_hours_per_truck_year"] * Q / (1000 * n_["output_thousand_m3_per_truck_year"]) - 120 * n_["distance_km"] / n_["speed_kmh"]).round(2))

print("\n== Table 4, hindcast")
naive = VOL.sum() * DAYS23 / 243
ok = np.array([1, 2, 3, 5, 7])                      # without January, May and July
for k in VAR:
    p = hindcast(k)
    print("variant", k, p.round(0), "total", round(p.sum()), pc(p.sum() / VOL.sum() - 1), "MAPE", pc(abs(p / VOL - 1).mean()),
          "| without 3 months: total", pc(p[ok].sum() / VOL[ok].sum() - 1), "MAPE", pc(abs(p[ok] / VOL[ok] - 1).mean()))
print("naive MAPE", pc(abs(naive / VOL - 1).mean()), "| without 3 months", pc(abs(VOL[ok].sum() * DAYS23[ok] / DAYS23[ok].sum() / VOL[ok] - 1).mean()))
print("volume implied by haulage work and distance", (TONNES / RHO).round(0), "ratio to reported", TONNES / RHO / VOL)

print("\n== Table 5")
for L in (2.12, 2.15, 2.2, 2.28, 2.4, 2.5, 2.6, 3.0):
    x = simulate_years(L)
    print(L, "capacity", [round(capacity(L, k), 1) for k in VAR], "5-95%", np.percentile(x, [5, 95]).round(1),
          "chance v1, v2, v3", pc(chance(L, k=1)), pc((x >= PLAN).mean()), pc(chance(L, k=3)))
print("own class distances", [round(capacity(VAR[k], k), 2) for k in VAR])
for k in VAR:
    print("variant", k, "break-even", round(bisect(lambda L: capacity(L, k) - PLAN, 1.5, 4), 3), "trigger 80%", round(trigger(k=k), 3),
          "central need at 3.0 km", round(trucks_central(3.0, k), 2), "80% need", trucks_chance(3.0, k=k))
print("trigger over seeds 0-9, variant 2", [round(trigger(seed=q), 3) for q in range(10)])
print("chance at 2.12 km over seeds", [pc(chance(2.12, seed=q)) for q in range(10)])
print("three-month mean distances", [round(DIST[i:i + 3].mean(), 3) for i in range(6)])

print("\n== Variation in the monthly records (Section 2.4)")
hrs = WORK * 1000 / TKMH
mod = np.array([(N23 * 24 * DAYS23[m] * A * AVR[:, m] * U).sum() for m in range(8)])
prod = np.array([(60 * N23 * 24 * DAYS23[m] * A * AVR[:, m] * U * RHO * Q * VAR[2] * DIST[m] / L_FLEET
                  / (120 * VAR[2] * DIST[m] / L_FLEET / v + tau(2))).sum() / mod[m] for m in range(8)])
for name, r in (("worked hours, recorded / model", hrs / mod), ("t km per hour, recorded / model", TKMH / prod)):
    c = (r / r.mean()).std(ddof=1)
    print(name, r, "mean", round(r.mean(), 3), "CV", pc(c), "CV of an 8-month mean", pc(c / 8 ** 0.5))

print("\n== Table 6, assumed standard deviations: chance at 2.12 km, 80% trigger, trucks for 80% at 3.0 km")
cases = {"base": {}, "all halved": dict(sd_speed=.025, sd_cycle=.015, sd_hours=.015), "all doubled": dict(sd_speed=.1, sd_cycle=.06, sd_hours=.06)}
for q in SD:
    cases[q + " halved"], cases[q + " doubled"] = {q: SD[q] / 2}, {q: SD[q] * 2}
cases["all +2 points"] = {q: SD[q] + .02 for q in SD}
cases["all -2 points"] = {q: SD[q] - .02 for q in SD}
cases["all zero"] = {q: 0 for q in SD}
cases["no residual"] = dict(residual=False)
cases["no recalibration"] = dict(recalibrate=False)
cases["without January, May and July"] = dict(months=ok)
for name, kw in cases.items():
    print(f"{name:32s}", pc(chance(2.12, **kw)), round(trigger(**kw), 3), trucks_chance(3.0, **kw), "sd at 2.12 km", round(simulate_years(2.12, **kw).std(), 2))

print("\n== Other sensitivity (Section 3.4)")
print("delay of three months: chance", pc(chance(2.12, delay=3)), "capacity", round(capacity(2.12, trucks=np.append(CONST, C24.mean() - 27 / 12)), 1),
      "no deliveries", round(capacity(2.12, trucks=np.append(CONST, 21.)), 1))
f = lambda L: capacity(L, exponent=.2)
print("speed rising with distance: capacity at 3.0 km", round(f(3.0), 1), "break-even", round(bisect(lambda L: f(L) - PLAN, 1.5, 4), 2))
for w in (.5, 1.0):
    for name, e in (("class III", np.array([0, 0, 0, w])), ("all classes", np.full(4, w))):
        print(f"extra {w} min, {name}: capacity with 14 trucks", round(capacity(3.0, n=14, extra=e), 1), "central need", round(trucks_central(3.0, extra=e), 2), "regret r=2:", regret(2, extra=e).argmin())
b = capacity(3.0) + 0
print("source calendar 365 instead of 366 days (hours of 2024 x 366/365): break-even", round(bisect(lambda L: capacity(L) * 366 / 365 - PLAN, 1.5, 4), 3), "central need", round((PLAN * 365 / 366 - b) / (capacity(3.0, n=1) - b), 2))

print("\n== Table 7 and regret (Section 3.5)")
for n in (8, 14, 16, 17):
    print(n, "trucks: plan covered to", round(bisect(lambda L: capacity(L, n=n) - PLAN, 1.5, 4), 3), "capacity at 3.0", round(capacity(3.0, n=n), 2), "chance", pc(chance(3.0, n=n)))
for k in VAR:
    print("variant", k, "r = 1, 2, 4:", [int(regret(r, k).argmin()) for r in (1, 2, 4)])
for r in (1, 2, 4):
    g = regret(r)
    print("r", r, "best", g.argmin(), "max regret for n = 5..12", g[5:13].round(4), "| range 1.9-3.2 km:", regret(r, lo=1.9, hi=3.2).argmin())
print("revised target 35.9: central need", round(trucks_central(3.0, plan=LIMIT), 2), "regret", [int(regret(r, plan=LIMIT).argmin()) for r in (1, 2, 4)])
same = max(abs(regret(r, plan=LIMIT) - regret(r, cap_output=LIMIT)).max() for r in (1, 2, 4))
print("largest difference between the regret for the target 35.9 and for the plan 37 with output limited to 35.9:", f"{same:.1e}")
save = fm.Q.copy(), fm.CYCLE.copy(), fm.VAR[2].copy()
fm.Q = arr(IN["payload_t"]) / 2.55
fm.CYCLE = 60 * H * fm.Q / (1000 * Y)
fm.VAR[2] = np.array([1.96, 1.76, 2.13, 2.51])
print("rounded density 2.55 and distance 2.51, r = 4:", regret(4)[9:13].round(4), "best", regret(4).argmin(), "; r = 1, 2:", regret(1).argmin(), regret(2).argmin())
fm.Q, fm.CYCLE, fm.VAR[2] = save

with open("grid_results.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["distance_km"] + [f"capacity_v{k}" for k in VAR] + ["chance_v2_n0", "chance_v2_n8", "chance_v2_n14", "chance_v2_n17", "trucks_central_v1", "trucks_central_v2", "trucks_central_v3", "trucks_central_v4"])
    for L in np.round(np.arange(1.9, 3.2001, .01), 2):
        w.writerow([L] + [round(capacity(L, k), 4) for k in VAR] + [round(chance(L, n=n), 5) for n in (0, 8, 14, 17)] + [int(np.ceil(trucks_central(L, k) - 1e-9)) for k in VAR])
