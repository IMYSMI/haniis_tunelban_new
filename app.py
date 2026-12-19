"""
API RP 985 Refractory Thermal Calculator & Reverse Evolutionary Designer
Run locally with: streamlit run app.py
"""
from math import exp, log, pi, sqrt
import re,json
from math import ceil,floor,hypot
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# ==========================================
# 1. CORE API RP 985 CALCULATION ENGINE (unchanged)
# ==========================================
SIGMA = 0.1714e-8
G = 32.174 * 3600**2

Z = [(500, 23.60), (1000, 14.85), (1500, 14.13), (2000, 15.61)]
IC = [(500, 3.32), (1000, 3.02), (1500, 3.24), (2000, 3.60)]
IB = [(500, 0.57), (1000, 0.80), (1500, 1.13), (2000, 1.60)]

LININGS = {
    1: ("Lining 1 · 1 layer (Castable X)", [("Castable X", 6.0, [(0, 4.0)])]),
    2: ("Lining 2 · 1 layer (Castable Y)", [("Castable Y", 6.0, [(500, 0.25), (1000, 0.50), (1500, 1.0), (2000, 2.0)])]),
    3: ("Lining 3 · 2 layers (Castable Z + Insulating Cast)", [("Castable Z", 6.0, Z), ("Insulating Cast", 4.0, IC)]),
    4: ("Lining 4 · 3 layers (Castable Z + Insul. Cast + Board)", [("Castable Z", 6.0, Z), ("Insulating Cast", 4.0, IC), ("Insulation board", 1.5, IB)]),
    5: ("Lining 5 · 3 layers (extended to 2500 °F)", [
        ("Castable Z ext", 6.0, [(500, 23.60), (1000, 14.85), (2000, 15.61), (2500, 19.0)]),
        ("Insulating Cast ext", 4.0, [(0, 4.05), (1000, 3.02), (2000, 3.60), (2500, 4.0)]),
        ("Insulation board ext", 1.5, [(0, 0.36), (500, 0.57), (1000, 0.80), (2000, 1.60)]),
    ]),
}

# Upper temperature limits (°F) of the experimental k-data per layer (API RP 985 Section 8.3)
LAYER_MAX_TEMP_F = {
    1: [2500.0],
    2: [2000.0],
    3: [2000.0, 2000.0],
    4: [2000.0, 2000.0, 2000.0],
    5: [2500.0, 2500.0, 2000.0],
}

# (geom, d_dict, lining_id, thick_list, eps, t0, wind, t1, expected_ts, expected_q)
PRESETS = {
    "Custom input": None,
    "Case 1: Horiz. Cylinder | Lining 1 | 0 mph": ("hcyl", {"D": 8.0}, 1, [6.0], 0.8, 100.0, 0.0, 2000.0, 413, 991),
    "Case 2: Horiz. Cylinder | Lining 1 | 10 mph": ("hcyl", {"D": 8.0}, 1, [6.0], 0.8, 100.0, 10.0, 2000.0, 385, 1008),
    "Case 3: Horiz. Cylinder | Lining 1 | -5 °F": ("hcyl", {"D": 8.0}, 1, [6.0], 0.8, -5.0, 10.0, 2000.0, 330, 1042),
    "Case 4: Horiz. Cylinder | Lining 2 (variable k)": ("hcyl", {"D": 8.0}, 2, [6.0], 0.8, -5.0, 10.0, 2000.0, 78, 208),
    "Case 5: Vert. Cylinder | Lining 2 | 0 mph": ("vcyl", {"D": 6.0, "h": 30.0}, 2, [6.0], 0.8, 100.0, 0.0, 2000.0, 198, 201),
    "Case 6: Vert. Cylinder | Lining 3": ("vcyl", {"D": 6.0, "h": 30.0}, 3, [6.0, 4.0], 0.8, 100.0, 0.0, 2000.0, 388, 873),
    "Case 7: Vert. Cylinder | Lining 4": ("vcyl", {"D": 6.0, "h": 30.0}, 4, [6.0, 4.0, 1.5], 0.8, 100.0, 0.0, 2000.0, 272, 419),
    "Case 8: Vert. Cylinder | Lining 5 | 2500 °F": ("vcyl", {"D": 30.0, "h": 8.0}, 5, [6.0, 4.0, 1.5], 0.8, -5.0, 10.0, 2500.0, 235, 649),
    "Case 9: Vertical Wall (30x6 ft) | Lining 4": ("wall", {"h": 30.0, "l": 6.0}, 4, [6.0, 4.0, 1.5], 0.8, 100.0, 0.0, 2000.0, 283, 457),
    "Case 10: Vertical Wall (6x30 ft) | Lining 4": ("wall", {"h": 6.0, "l": 30.0}, 4, [6.0, 4.0, 1.5], 0.8, 100.0, 0.0, 2000.0, 281, 458),
    "Case 11: Vertical Wall | Lining 4 | -5 °F, 10 mph": ("wall", {"h": 6.0, "l": 30.0}, 4, [6.0, 4.0, 1.5], 0.8, -5.0, 10.0, 2000.0, 161, 475),
    "Case 12: Vertical Wall | Lining 5 | ε 0.15": ("wall", {"h": 6.0, "l": 30.0}, 5, [6.0, 4.0, 1.5], 0.15, -5.0, 10.0, 2500.0, 302, 651),
    "Case 13: Roof (6x30 ft) | Lining 4 | 0 mph": ("roof", {"l": 6.0, "w": 30.0}, 4, [6.0, 4.0, 1.5], 0.8, 100.0, 0.0, 2000.0, 267, 460),
    "Case 14: Roof (30x6 ft) | Lining 4 | 0 mph": ("roof", {"l": 30.0, "w": 6.0}, 4, [6.0, 4.0, 1.5], 0.8, 100.0, 0.0, 2000.0, 267, 460),
    "Case 15: Roof | Lining 4 | -5 °F, 10 mph": ("roof", {"l": 30.0, "w": 6.0}, 4, [6.0, 4.0, 1.5], 0.8, -5.0, 10.0, 2000.0, 158, 476),
    "Case 16: Roof | Lining 5 | 2500 °F, ε 0.15": ("roof", {"l": 30.0, "w": 6.0}, 5, [6.0, 4.0, 1.5], 0.15, -5.0, 10.0, 2500.0, 285, 654),
    "Case 17: Floor (6x30 ft) | Lining 4 | 0 mph": ("floor", {"l": 6.0, "w": 30.0}, 4, [6.0, 4.0, 1.5], 0.8, 100.0, 0.0, 2000.0, 317, 452),
    "Case 18: Floor (30x6 ft) | Lining 4 | 0 mph": ("floor", {"l": 30.0, "w": 6.0}, 4, [6.0, 4.0, 1.5], 0.8, 100.0, 0.0, 2000.0, 317, 452),
    "Case 19: Floor | Lining 4 | -5 °F, 10 mph": ("floor", {"l": 30.0, "w": 6.0}, 4, [6.0, 4.0, 1.5], 0.8, -5.0, 10.0, 2000.0, 167, 475),
    "Case 20: Floor | Lining 5 | 2500 °F, ε 0.15": ("floor", {"l": 30.0, "w": 6.0}, 5, [6.0, 4.0, 1.5], 0.15, -5.0, 10.0, 2500.0, 332, 647),
}


def k_poly(points):
    t, k = zip(*points)
    return np.poly1d(np.polyfit(t, k, min(3, len(points) - 1)))


def k_eff(poly, t1, t2):
    if isinstance(poly,tuple):
        a,b,c,d = poly
        return max(a+b*(t1+t2)/2+c*(t1*t1+t1*t2+t2*t2)/3+d*(t1+t2)*(t1*t1+t2*t2)/4,1e-4)
    if abs(t2 - t1) < 1e-9:
        return max(float(poly(t1)), 1e-4)
    P = poly.integ()
    return max(float((P(t2) - P(t1)) / (t2 - t1)), 1e-4)


def air(tf):
    tk = max((tf - 32.0) / 1.8 + 273.15, 50.0)
    kf = 6.325e-6 * sqrt(tk) / (1.0 + 245.4 * (10.0 ** (-12.0 / tk)) / tk) * 241.77
    mu = 145.8 * tk * sqrt(tk) / (tk + 110.4) * 241.9e-7
    pr = max(0.7189 - tf * (1.6349e-4 - tf * (1.8106e-7 - 5.6617e-11 * tf)), 0.1)
    cp = max(0.24008 - tf * (1.2477e-6 - tf * (4.0489e-8 - 1.6088e-11 * tf)), 0.1)
    rho = 22.0493 / tk
    return kf, mu / rho, pr, cp, rho, 1.0 / (1.8 * tk), mu


def h_out(ts, t0, eps, wind, geom, d):
    Ts, To = max(ts + 459.67, 1.0), max(t0 + 459.67, 1.0)
    hr = SIGMA * eps * (Ts**3 + Ts**2 * To + Ts * To**2 + To**3)
    kf, nu, pr, cp, rho, beta, _ = air(0.5 * (ts + t0))
    dT = abs(Ts - To)
    V = max(wind, 0.0) * 5280.0
    Ra = lambda L: G * beta * rho * cp * dT * (L**3) / (nu * kf)

    if geom in ("wall", "vcyl"):
        Ln = d["h"]
        Nun = (0.825 + 0.387 * Ra(Ln)**(1/6) / (1 + (0.492 / pr)**(9/16))**(8/27))**2
    elif geom == "hcyl":
        Ln = d["D"]
        Nun = (0.60 + 0.387 * Ra(Ln)**(1/6) / (1 + (0.559 / pr)**(9/16))**(8/27))**2
    elif geom == "sphere":
        Ln = d["D"]
        Nun = 2.0 + 0.589 * Ra(Ln)**0.25 / (1 + (0.469 / pr)**(9/16))**(4/9)
    else:
        Ln = d["l"] * d["w"] / (2.0 * (d["l"] + d["w"]))
        r = Ra(Ln)
        heat_flow_up = (geom == "roof" and ts >= t0) or (geom == "floor" and ts < t0)
        Nun = (0.54 * r**0.25 if r < 1e7 else 0.15 * r**(1/3)) if heat_flow_up else 0.27 * r**0.25

    if geom in ("wall", "roof", "floor"):
        Lf = d["l"]
        Re = V * Lf / nu
        Nuf = (0.6744 * sqrt(Re) * pr**(1/3) / (1 + (0.0468 / pr)**(2/3))**0.25 if Re < 5e5
               else max((0.037 * Re**0.8 - 871.0) * pr**(1/3), 0.0))
    elif geom in ("hcyl", "vcyl"):
        Lf = d["D"]
        Re = V * Lf / nu
        Nuf = 0.3 + 0.62 * sqrt(Re) * pr**(1/3) / (1 + (0.4 / pr)**(2/3))**0.25 * (1 + (Re / 282000.0)**(5/8))**0.8
    else:
        Lf = d["D"]
        _, nu_inf, pr_inf, _, _, _, mu_inf = air(t0)
        _, _, _, _, _, _, mu_s = air(ts)
        Re_inf = V * Lf / nu_inf
        Nuf = 2.0 + (0.4 * sqrt(Re_inf) + 0.060 * Re_inf**(2/3)) * pr_inf**0.4 * (mu_inf / mu_s)**0.25

    if geom == "hcyl":
        Nu = 0.3 + ((Nuf - 0.3)**4 + (Nun - 0.3)**4)**0.25
        hc = Nu * kf / Lf
    elif geom == "sphere":
        Nu = 2.0 + (max(Nuf - 2.0, 0.0)**4 + max(Nun - 2.0, 0.0)**4)**0.25
        hc = Nu * kf / Lf
    else:
        j = 3.5 if geom in ("roof", "floor") else 3.0
        hc = ((Nuf * kf / Lf)**j + (Nun * kf / Ln)**j)**(1.0 / j)

    return hr + hc, hr, hc


# Precompute polynomials once for speed during evolutionary optimization
PRECOMPUTED_POLYS = {
    lid: [k_poly(p) for _, _, p in LININGS[lid][1]] for lid in LININGS
}


def solve_api985(geom, d, lining_id, thick, eps, t0, wind, t1, polys=None, tolerance=0.1):
    if polys is None:
        polys = PRECOMPUTED_POLYS[lining_id]
    n = len(polys)

    if geom in ("hcyl", "vcyl", "sphere") and sum(thick) >= d["D"] * 6.0:
        raise ValueError(f"Total refractory thickness ({sum(thick):.2f} in.) exceeds vessel inner radius ({d['D']*6.0:.2f} in.).")

    x = np.concatenate(([0.0], np.cumsum(thick, dtype=float)))
    if geom in ("hcyl", "vcyl", "sphere"):
        x = d["D"] * 6.0 - x[-1] + x

    ts_init = t0 + 0.1 * (t1 - t0)
    t = np.concatenate(([t1], t1 + (ts_init - t1) * (x[1:] - x[0]) / (x[-1] - x[0])))

    alpha, prev_err = 1.0, float("inf")
    for it in range(500):
        ke = [k_eff(polys[m], t[m + 1], t[m]) for m in range(n)]
        if geom in ("hcyl", "vcyl"):
            R = [x[-1] * log(x[m + 1] / x[m]) / ke[m] for m in range(n)]
        elif geom == "sphere":
            R = [(x[-1]**2) * (x[m + 1] - x[m]) / (ke[m] * x[m] * x[m + 1]) for m in range(n)]
        else:
            R = [(x[m + 1] - x[m]) / ke[m] for m in range(n)]

        h_tot, hr, hc = h_out(t[-1], t0, eps, wind, geom, d)
        Ro = 1.0 / h_tot
        q = (t1 - t0) / (sum(R) + Ro)

        new = [t1]
        for m in range(n):
            new.append(new[-1] - q * R[m])
        new = np.array(new, dtype=float)

        err = float(np.max(np.abs(new - t)))
        if err < tolerance:
            t = new
            ke = [k_eff(polys[m], t[m + 1], t[m]) for m in range(n)]
            return t, q, ke, R, h_tot, hr, hc, it + 1

        if err > prev_err and it > 3:
            alpha = max(0.25, alpha * 0.7)
        prev_err = err
        t = (1.0 - alpha) * t + alpha * new

    raise RuntimeError("Solver did not converge within 500 iterations.")


# ==========================================
# 2. EVOLUTIONARY OPTIMIZER (Differential Evolution - DE/rand/1/bin)
# ==========================================
def library(rows=None):
    if rows is None:
        result = []
        for name, pts in MATERIALS.items():
            group = ("Castable" if name.startswith("Castable") else
                     "Insulation board" if "board" in name else "Insulating castable")
            limit = 2500 if name in ("Castable X", "Castable Z ext", "Insulating Cast ext") else 2000
            result.append(dict(name=name, group=group, low=-459.67, high=limit,
                               points=pts, poly=k_poly(pts)))
        return result
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a non-empty JSON array.")
    result = []
    for row in rows:
        name, group, lo, hi, points = (row[k] for k in ("name","group","minC","maxC","points"))
        if (not all(isinstance(x,str) and x.strip() and not re.search(r"""[<>&"']""",x) for x in (name,group))
                or any(m["name"] == name for m in result) or not -273.15 < lo < hi
                or not np.isfinite([lo,hi]).all() or not isinstance(points,list)
                or len(points) in (0,2,3)):
            raise ValueError("Invalid company material or duplicate name.")
        pts = sorted((t*1.8+32,k/K_TO_SI) for t,k in points)
        if (not np.isfinite(pts).all() or len(set(t for t,k in pts)) != len(pts)
                or any(t <= -459.67 or k <= 0 for t,k in pts)):
            raise ValueError("Check company temperatures and conductivity.")
        result.append(dict(name=name,group=group,low=lo*1.8+32,high=hi*1.8+32,
                           points=pts,poly=k_poly(pts)))
    return result


def run_evolutionary_design(geom,d,eps,t0,wind,t1,target,maximum,step,layers,source,pop_size,generations):
    n = len(layers)
    radius = d.get("D",0)*6
    if not (1 <= n <= 5 and t1 > target > t0 and maximum > 0 and (not radius or maximum < radius)):
        raise ValueError("Require hot face > target > ambient and maximum thickness below shell radius.")
    def span(t):
        if geom == "sphere":
            return radius*t/(radius-t)
        return -radius*log(1-t/radius) if radius else t
    qlim = h_out(target,t0,eps,wind,geom,d)[0]*(target-t0)
    required = (t1-target)/qlim
    klim = span(maximum)/required
    base, free = [], []
    for i,l in enumerate(layers):
        if source == "custom":
            if not (l["hi"] >= l["lo"] >= 1e-4 and l["hot"] > l["cold"]):
                raise ValueError(f"Layer {i+1}: check k and service limits.")
        elif not l["options"]:
            raise ValueError(f"Layer {i+1}: select a family.")
        if l["fixed"] is not None:
            if l["fixed"] < l["min"]:
                raise ValueError("Fixed thickness below minimum.")
            base.append(l["fixed"])
        else:
            free.append(i)
            base.append(ceil(l["min"]/step-1e-10)*step if step else l["min"])
    room = maximum-sum(base)
    if room < -1e-9:
        raise ValueError("Rounded minimums and locks exceed total thickness.")
    budget = max(0,floor(room/step+1e-9) if step else room)
    archive = {}
    def evaluate(v):
        th = base.copy()
        weights = [v[i+1]+1e-10 for i in free]
        w = sum(weights)
        left = round(budget*v[0]) if step else budget*v[0]
        for i,wt in zip(free,weights):
            a = left if i == free[-1] else left*wt/w
            if step:
                a = round(a)
            th[i] += a*(step or 1)
            left -= a
            w -= wt
        mats = []
        for i,l in enumerate(layers):
            g = v[n+1+i]
            if source == "custom":
                k = l["lo"]+g*(l["hi"]-l["lo"])
                mats.append(dict(name=f"Custom {i+1}", group="Target k", points=[(0,k)],
                                 low=l["cold"],high=l["hot"],poly=np.poly1d([k])))
            else:
                ms = l["options"]
                mats.append(ms[min(len(ms)-1,int(g*len(ms)))])
        key = (tuple(th),tuple((m["name"],m["points"][0][1]) for m in mats))
        if key in archive:
            return archive[key]
        try:
            t,q,k,r,h,hr,hc,_ = solve_api985(geom,d,None,th,eps,t0,wind,t1,[tuple(float(m["poly"][j]) for j in range(4)) for m in mats],tolerance=1e-5)
        except (ArithmeticError,RuntimeError,ValueError):
            return None
        if not np.isfinite(q) or q<=0 or sum(th)>maximum+1e-9:
            return None
        violation = max(0,t[-1]-target)
        for i,m in enumerate(mats):
            a,b = t[i+1],t[i]
            lo,hi = m["low"],m["high"]
            p = m["poly"]
            if len(m["points"])>1:
                if source == "company":
                    lo,hi = max(lo,m["points"][0][0]),min(hi,m["points"][-1][0])
                xs = [a,b]+[z.real for z in np.roots(np.polyder(p)) if np.isreal(z) and a<z.real<b]
                if min(p(xs)) < 1e-4:
                    return None
            violation += max(0,lo-a-1e-8)+max(0,b-hi-1e-8)
        row = dict(thick=th,total_thick=sum(th),mats=mats,ts=t[-1],q=q,t_prof=t,
                   ke_list=k,R_list=r,h_tot=h,hr=hr,hc=hc,violation=violation,
                   equiv=span(sum(th))/sum(r),balanced_score=hypot(q/qlim,sum(th)/maximum))
        archive[key] = row
        return row

    rng = np.random.default_rng(985)
    width = 2*n+1
    def cost(s,mode):
        if s is None:
            return float("inf")
        if s["violation"]:
            return 1e6+s["violation"]
        return (s["q"]/qlim,s["total_thick"]/maximum+1e-8*s["q"]/qlim,s["balanced_score"])[mode]
    for mode in range(3):
        pop = rng.random((pop_size,width))
        for j in range(min(12,pop_size)):
            pop[j,0] = [0,1,.5,1][j%4]
            pop[j,1:n+1] = 1
            for i,l in enumerate(layers):
                if source == "custom":
                    ratio = (klim-l["lo"])/(l["hi"]-l["lo"] or 1)
                    pop[j,n+1+i] = 0 if j<4 else np.clip(ratio,0,1) if j<8 else 1
                elif j<4:
                    ms = l["options"]
                    pop[j,n+1+i] = (np.argmin([k_eff(m["poly"],target,t1) for m in ms])+.5)/len(ms)
        costs = [cost(evaluate(v),mode) for v in pop]
        for _ in range(generations):
            for i in range(pop_size):
                a,b,c = rng.choice([j for j in range(pop_size) if j!=i],3,replace=False)
                mask = rng.random(width)<.85
                mask[rng.integers(width)] = True
                trial = np.clip(np.where(mask,pop[a]+.68*(pop[b]-pop[c]),pop[i]),0,1)
                trial = np.where(rng.random(width)<.025,rng.random(width),trial)
                score = cost(evaluate(trial),mode)
                if score <= costs[i]:
                    pop[i],costs[i] = trial,score
    pool = sorted((s for s in archive.values() if not s["violation"]),key=lambda s:s["balanced_score"])
    if not pool:
        raise ValueError("No feasible design found. Check shell target, thickness and material limits.")
    cats = {name:min(pool,key=lambda s:cost(s,j)) for j,name in enumerate(("thermal","thickness","balanced"))}
    ranked = list({id(s):s for s in cats.values()}.values())
    for s in pool:
        if not any(all(abs(s["thick"][i]-r["thick"][i])<.05 and
                       s["mats"][i]["name"]==r["mats"][i]["name"] and
                       abs(s["ke_list"][i]-r["ke_list"][i])<.01 for i in range(n)) for r in ranked):
            ranked.append(s)
        if len(ranked)>=20:
            break
    ranked.sort(key=lambda s:s["balanced_score"])
    for i,s in enumerate(ranked,1):
        s["rank"] = i
    return cats,ranked,qlim,required,klim


# 3. UNIT CONVERSION LAYER (UI only - engine works in US units)
# ==========================================
FT_M = 0.3048            # 1 ft  = 0.3048 m
IN_MM = 25.4             # 1 in  = 25.4 mm
MPH_MS = 0.44704         # 1 mph = 0.44704 m/s
BTU_HFT2_TO_WM2 = 3.154591      # Btu/(h·ft²)        -> W/m²
BTU_HFT_TO_WM = 0.961519        # Btu/(h·ft)         -> W/m
H_TO_SI = 5.678263              # Btu/(h·ft²·°F)     -> W/(m²·K)
K_TO_SI = 0.1442279             # Btu·in/(h·ft²·°F)  -> W/(m·K)
R_TO_SI = 0.1761102             # h·ft²·°F/Btu      -> m²·K/W

US_UNIT = {"len": "ft", "thk": "in.", "temp": "°F", "wind": "mph"}
SI_UNIT = {"len": "m", "thk": "mm", "temp": "°C", "wind": "m/s"}

_TO_SI = {
    "len": lambda v: v * FT_M,
    "thk": lambda v: v * IN_MM,
    "temp": lambda v: (v - 32.0) / 1.8,
    "wind": lambda v: v * MPH_MS,
}
_TO_US = {
    "len": lambda v: v / FT_M,
    "thk": lambda v: v / IN_MM,
    "temp": lambda v: v * 1.8 + 32.0,
    "wind": lambda v: v / MPH_MS,
}


US_UNIT["k"], SI_UNIT["k"] = "Btu·in/(h·ft²·°F)", "W/(m·K)"
_TO_SI["k"] = lambda x:x*K_TO_SI
_TO_US["k"] = lambda x:x/K_TO_SI

def to_si(kind, v):
    return None if v is None else _TO_SI[kind](v)


def to_us(kind, v):
    return None if v is None else _TO_US[kind](v)


def convert_inputs_on_toggle():
    """When the unit switch flips, convert the numbers already typed so nothing is lost."""
    si_now = st.session_state.get("si_units", False)
    for key, kind in st.session_state.get("_unit_reg", {}).items():
        if key in st.session_state:
            v = st.session_state[key]
            st.session_state[key] = to_si(kind, v) if si_now else to_us(kind, v)


# ==========================================
# 4. SHARED UI RENDERING HELPERS
# ==========================================
PALETTE = ["#e4572e", "#f3a712", "#5b9bd5", "#7a8b99"]


def get_unit_converters(si_flag):
    if si_flag:
        return {
            "U_T": "°C", "U_DT": "K", "U_LEN": "mm", "U_Q": "W/m²",
            "U_QL": "W/m", "U_H": "W/(m²·K)", "U_K": "W/(m·K)", "U_R": "m²·K/W",
            "T": lambda f: (f - 32.0) / 1.8,
            "DT": lambda f: f / 1.8,
            "LEN": lambda inch: inch * IN_MM,
            "Q": lambda v: v * BTU_HFT2_TO_WM2,
            "QL": lambda v: v * BTU_HFT_TO_WM,
            "HC": lambda v: v * H_TO_SI,
            "KE": lambda v: v * K_TO_SI,
            "RR": lambda v: v * R_TO_SI,
            "r_fmt": ".4f", "len_fmt": ".0f",
        }
    return {
        "U_T": "°F", "U_DT": "°F", "U_LEN": "in.", "U_Q": "Btu/(h·ft²)",
        "U_QL": "Btu/(h·ft)", "U_H": "Btu/(h·ft²·°F)", "U_K": "Btu·in/(h·ft²·°F)", "U_R": "h·ft²·°F/Btu",
        "T": lambda v: v, "DT": lambda v: v, "LEN": lambda v: v,
        "Q": lambda v: v, "QL": lambda v: v, "HC": lambda v: v,
        "KE": lambda v: v, "RR": lambda v: v,
        "r_fmt": ".3f", "len_fmt": ".1f",
    }


def render_solution_details(geom, d, lining_id, thick, t0, t1, t_prof, q_flux, ke_list, R_list, h_tot, hr, hc, si_flag, forward_layers=None):
    title, layers_info = LININGS.get(lining_id, ("Custom", []))
    if forward_layers is not None:
        layers_info = forward_layers
        title = f"Custom · {len(layers_info)} layers" if lining_id == "custom" else " + ".join(layer[0] for layer in layers_info)
    u = get_unit_converters(si_flag)
    T, DT, LEN, Q, QL, HC, KE, RR = u["T"], u["DT"], u["LEN"], u["Q"], u["QL"], u["HC"], u["KE"], u["RR"]
    U_T, U_DT, U_LEN, U_Q, U_QL, U_H, U_K, U_R = u["U_T"], u["U_DT"], u["U_LEN"], u["U_Q"], u["U_QL"], u["U_H"], u["U_K"], u["U_R"]

    ts = float(t_prof[-1])
    if ts < 200:
        grad, status = "linear-gradient(135deg,#2e9e6b,#1f7a52)", "Cool shell"
    elif ts < 300:
        grad, status = "linear-gradient(135deg,#e0a21b,#c27d0e)", "Warm shell"
    else:
        grad, status = "linear-gradient(135deg,#e4572e,#b83a17)", "Hot shell"

    st.markdown(
        f"""
<div class="hero" style="background:{grad}">
  <div class="lbl">Predicted shell temperature · {title}</div>
  <div class="big">{T(ts):.0f} {U_T}</div>
  <div class="note">{status} · {DT(ts - t0):+.0f} {U_DT} vs ambient</div>
</div>
""",
        unsafe_allow_html=True,
    )

    total_th = sum(thick)
    if geom in ("hcyl", "vcyl"):
        third = (f"{QL(pi * d['D'] * q_flux):,.0f}", f"{U_QL} of length", "Heat loss per length")
    else:
        third = (f"{LEN(total_th):{u['len_fmt']}}", "mm" if si_flag else "inches", "Lining thickness")

    st.markdown(
        f"""
<div class="grid">
  <div class="kpi"><div class="l">Heat loss</div><div class="v">{Q(q_flux):,.0f}</div><div class="u">{U_Q}</div></div>
  <div class="kpi"><div class="l">{third[2]}</div><div class="v">{third[0]}</div><div class="u">{third[1]}</div></div>
  <div class="kpi"><div class="l">Outer film h</div><div class="v">{HC(h_tot):.2f}</div><div class="u">{U_H}</div></div>
  <div class="kpi"><div class="l">Radiation / convection</div><div class="v">{HC(hr):.1f} / {HC(hc):.1f}</div><div class="u">{U_H}</div></div>
</div>
""",
        unsafe_allow_html=True,
    )

    # Temperature profile chart
    st.markdown('<div class="sec">Temperature through the lining</div>', unsafe_allow_html=True)
    edges = LEN(np.concatenate(([0.0], np.cumsum(thick))))
    t_disp = np.array([T(v) for v in t_prof])
    names = [f"{i+1}. {n}" if lining_id == "custom" else n for i,(n,_,_) in enumerate(layers_info)]
    layer_colors = [PALETTE[i % len(PALETTE)] for i in range(len(names))]
    y_lo = T(min(t0, ts) - 0.05 * abs(t1 - t0))
    y_hi = T(t1 + 0.05 * abs(t1 - t0))
    bands = pd.DataFrame({
        "Layer": names,
        "x0": edges[:-1],
        "x1": edges[1:],
        "y0": [y_lo] * len(names),
        "y1": [y_hi] * len(names),
    })
    color_scale = alt.Scale(domain=names, range=layer_colors)
    bg = alt.Chart(bands).mark_rect(opacity=0.22).encode(
        x=alt.X("x0:Q", title=f"Distance from hot face ({U_LEN})"),
        x2="x1:Q",
        y=alt.Y("y0:Q", title=f"Temperature ({U_T})"),
        y2="y1:Q",
        color=alt.Color("Layer:N", scale=color_scale, legend=alt.Legend(orient="bottom", title=None)),
    )
    line_df = pd.DataFrame({"x": edges, "T": t_disp})
    line = alt.Chart(line_df).mark_line(strokeWidth=3, color="#d62728", point=alt.OverlayMarkDef(size=70, color="#d62728")).encode(
        x="x:Q", y="T:Q", tooltip=[alt.Tooltip("x:Q", title=f"Depth ({U_LEN})", format=".1f"),
                                    alt.Tooltip("T:Q", title=f"Temp ({U_T})", format=".0f")])
    labels = alt.Chart(line_df).mark_text(dy=-12, fontWeight="bold", fontSize=12).encode(
        x="x:Q", y="T:Q", text=alt.Text("T:Q", format=".0f"))
    chart = (bg + line + labels).properties(height=300).configure_axis(grid=False)
    st.altair_chart(chart, width="stretch")

    # Layer cards
    st.markdown('<div class="sec">Layers</div>', unsafe_allow_html=True)
    cards = ""
    for i, nm in enumerate(names):
        cards += f"""
<div class="lay">
  <div class="bar" style="background:{layer_colors[i]}"></div>
  <div style="flex:1">
    <div class="nm">{nm} · {LEN(thick[i]):{'.0f' if si_flag else '.2f'}} {U_LEN}</div>
    <div class="tp">{T(t_prof[i]):.0f} {U_T} → {T(t_prof[i+1]):.0f} {U_T} &nbsp;(drop {DT(t_prof[i]-t_prof[i+1]):.0f} {U_DT})</div>
    <div class="tm">k<sub>eff</sub> {KE(ke_list[i]):.{3 if si_flag else 2}f} {U_K} · R {RR(R_list[i]):{u['r_fmt']}} {U_R if si_flag else ''}</div>
  </div>
</div>"""
    st.markdown(cards, unsafe_allow_html=True)

    # Where the temperature drop happens
    st.markdown('<div class="sec">Where the temperature drop happens</div>', unsafe_allow_html=True)
    drops = [float(t_prof[i] - t_prof[i + 1]) for i in range(len(names))] + [max(ts - t0, 0.0)]
    dn = names + ["Outside air film"]
    dc = layer_colors + ["#9aa5b1"]
    tot = sum(drops) or 1.0
    seg = "".join(
        f'<div style="width:{v / tot * 100:.2f}%;background:{c}" title="{n}: {DT(v):.0f} {U_DT}"></div>'
        for v, c, n in zip(drops, dc, dn)
    )
    leg = "".join(
        f'<span><i style="background:{c}"></i>{n} {v / tot * 100:.0f}%</span>' for v, c, n in zip(drops, dc, dn)
    )
    st.markdown(f'<div class="stack">{seg}</div><div class="leg">{leg}</div>', unsafe_allow_html=True)


# ==========================================
# 5. MAIN STREAMLIT PAGE SETUP
# ==========================================
st.set_page_config(page_title="API RP 985 Calculator & Optimizer", page_icon="🔥", layout="centered",
                   initial_sidebar_state="collapsed")

st.markdown(
    """
<style>
.block-container {padding: 1rem 0.9rem 3rem; max-width: 820px;}
h1 {font-size: 1.5rem !important; margin-bottom: 0 !important;}
.sub {opacity: .65; font-size: .85rem; margin-bottom: .4rem;}
.hero {border-radius: 18px; padding: 18px 16px; margin: 8px 0 12px; color: #fff;}
.hero .lbl {font-size: .8rem; opacity: .9; letter-spacing: .04em; text-transform: uppercase;}
.hero .big {font-size: 3rem; font-weight: 800; line-height: 1.1;}
.hero .note {font-size: .85rem; opacity: .95; margin-top: 2px;}
.grid {display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 14px;}
.cat-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin: 10px 0 16px;}
.cat-card {border: 1px solid rgba(128,128,128,.28); border-radius: 16px; padding: 12px 14px; background: rgba(128,128,128,.03);}
.cat-card .badge {font-size: .72rem; font-weight: 800; text-transform: uppercase; letter-spacing: .04em; margin-bottom: 4px;}
.cat-card .title {font-size: .95rem; font-weight: 700; margin-bottom: 6px;}
.cat-card .stat {font-size: .82rem; opacity: .85; line-height: 1.45;}
.kpi {border: 1px solid rgba(128,128,128,.28); border-radius: 14px; padding: 10px 12px;}
.kpi .l {font-size: .72rem; opacity: .65; text-transform: uppercase; letter-spacing: .03em;}
.kpi .v {font-size: 1.25rem; font-weight: 700;}
.kpi .u {font-size: .72rem; opacity: .6;}
.sec {font-size: 1.05rem; font-weight: 700; margin: 18px 0 6px;}
.lay {display: flex; gap: 10px; border: 1px solid rgba(128,128,128,.28); border-radius: 14px;
      padding: 10px 12px; margin-bottom: 8px;}
.lay .bar {width: 6px; border-radius: 4px; flex: none;}
.lay .nm {font-weight: 700; font-size: .95rem;}
.lay .tp {font-size: .8rem; opacity: .75;}
.lay .tm {font-size: .78rem; opacity: .6; margin-top: 2px;}
.stack {display: flex; height: 26px; border-radius: 8px; overflow: hidden; margin: 6px 0;}
.leg {display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: .78rem; opacity: .85;}
.leg i {display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px;}
.chk {font-size: .8rem; opacity: .7; margin-top: 10px; text-align: center;}
</style>
""",
    unsafe_allow_html=True,
)

st.title("🔥 API RP 985 Refractory Thermal Suite")
st.markdown('<div class="sub">Steady-state heat loss calculator & evolutionary reverse lining designer</div>', unsafe_allow_html=True)

SI = st.toggle("SI units (m · mm · °C · W)  —  off = US units (ft · in · °F · Btu)",
               key="si_units", on_change=convert_inputs_on_toggle)

GEOM_LABELS = {
    "hcyl": "Horizontal cylinder",
    "vcyl": "Vertical cylinder",
    "wall": "Vertical wall",
    "roof": "Roof (heat flows up)",
    "floor": "Floor (heat flows down)",
    "sphere": "Sphere",
}
LABEL_TO_GEOM = {v: k for k, v in GEOM_LABELS.items()}

_unit_reg = {}


def num(label, kind, us_default, us_min, us_max, us_step, si_step, key):
    """Number input shown in the active unit system; ALWAYS returns the value in US units."""
    _unit_reg[key] = kind
    kw = {} if key in st.session_state else {"value": None}
    if SI:
        if "value" in kw:
            kw["value"] = float(to_si(kind, us_default))
        v = st.number_input(f"{label} ({SI_UNIT[kind]})", min_value=to_si(kind, us_min),
                            max_value=to_si(kind, us_max), step=si_step, format="%.6f" if kind=="k" else "%.3f" if kind == "len" else "%.2f",
                            key=key, **kw)
        return float(to_us(kind, v))
    if "value" in kw:
        kw["value"] = float(us_default)
    return float(st.number_input(f"{label} ({US_UNIT[kind]})", min_value=us_min, max_value=us_max,
                                 step=us_step, format="%.6f" if kind=="k" else "%.2f", key=key, **kw))


MATERIALS = {name: pts for _, layers in LININGS.values() for name, _, pts in layers}
DATA_UNITS = ["°F, Btu·in/(h·ft²·°F)", "°C, W/(m·K)"]


def parse_table(raw, metric):
    points = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            t, k = map(float, re.split(r"\s*[,;]\s*|\s+", line.strip()))
        except ValueError:
            raise ValueError("Enter one temperature and one k per row.")
        if metric:
            t, k = t*1.8+32, k/K_TO_SI
        if not np.isfinite([t, k]).all() or t <= -459.67 or k <= 0:
            raise ValueError("Use valid temperatures and positive k.")
        points.append((t, k))
    if len(points) < 4 or len(set(t for t, _ in points)) != len(points):
        raise ValueError("Enter at least four rows with distinct temperatures.")
    return sorted(points)


# Top-level tabs: Forward Calculator vs Reverse Designer
main_tab_fwd, main_tab_rev = st.tabs([
    "🧮 Forward Calculator (Analyze Lining)",
    "🎯 Reverse Designer (Evolutionary Optimizer)"
])

# ==========================================
# TAB 1: FORWARD CALCULATOR (Original Mode)
# ==========================================
with main_tab_fwd:
    with st.expander("⚙️ Inputs", expanded=True):
        preset_name = st.selectbox("Start from a benchmark case", list(PRESETS.keys()))
        preset = PRESETS[preset_name]
        K = preset_name

        tab_g, tab_l, tab_c = st.tabs(["📐 Shape", "🧱 Lining", "🌡️ Conditions"])

        with tab_g:
            default_geom = GEOM_LABELS[preset[0]] if preset else "Horizontal cylinder"
            geom_label = st.selectbox("Equipment type", list(GEOM_LABELS.values()),
                                      index=list(GEOM_LABELS.values()).index(default_geom), key=f"geom_{K}")
            geom = LABEL_TO_GEOM[geom_label]
            d = {}
            if geom in ("hcyl", "vcyl", "sphere"):
                d["D"] = num("Shell inside diameter", "len", float(preset[1].get("D", 8.0)) if preset else 8.0,
                             0.5, None, 0.5, 0.1, f"D_{K}")
            if geom in ("vcyl", "wall"):
                d["h"] = num("Height", "len", float(preset[1].get("h", 30.0)) if preset else 30.0,
                             0.5, None, 1.0, 0.5, f"h_{K}")
            if geom in ("wall", "roof", "floor"):
                d["l"] = num("Length in wind direction", "len", float(preset[1].get("l", 30.0)) if preset else 30.0,
                             0.5, None, 1.0, 0.5, f"l_{K}")
            if geom in ("roof", "floor"):
                d["w"] = num("Width", "len", float(preset[1].get("w", 6.0)) if preset else 6.0,
                             0.5, None, 1.0, 0.5, f"w_{K}")

        with tab_l:
            def_lin = preset[2] if preset else 4
            lining_id = st.selectbox("Lining system (starting layout)", list(LININGS.keys()) + ["custom"],
                                     format_func=lambda k: "Custom" if k == "custom" else LININGS[k][0],
                                     index=list(LININGS.keys()).index(def_lin), key=f"lin_{K}")
            if lining_id == "custom":
                count = st.number_input("Number of layers (hot face to shell)", 1, 5, 1, step=1, key=f"count_{K}")
                layers_info = [("Castable X", 1.0, MATERIALS["Castable X"])] * count
            else:
                _, layers_info = LININGS[lining_id]
            thick, chosen, problems, manual = [], [], [], {}
            options = list(MATERIALS) + ["Manual k(T)"]
            for idx, (lname, def_th, _) in enumerate(layers_info):
                key = f"material_{K}_{lining_id}_{idx}"
                lname = st.selectbox(f"Layer {idx+1} material", options, index=options.index(lname), key=key)
                if lname == "Manual k(T)":
                    units = st.selectbox("Data units", DATA_UNITS, index=int(SI), key=key+"_units")
                    raw = st.text_area("T, k per row (4+ rows). Paste two columns.", key=key+"_rows")
                    lname = f"Manual {idx+1}"
                    try:
                        pts = parse_table(raw, units == DATA_UNITS[1])
                        manual[idx] = pts
                    except ValueError as err:
                        problems.append(f"Layer {idx+1}: {err}")
                        pts = []
                else:
                    pts = MATERIALS[lname]
                    if len(pts) == 1:
                        st.caption(f"Constant k = {pts[0][1]*(K_TO_SI if SI else 1):.7g} {DATA_UNITS[int(SI)].split(', ')[1]}")
                    else:
                        pairs = [f"{(t-32)/1.8:.2f} → {k*K_TO_SI:.7g}" if SI else f"{t:g} → {k:g}" for t,k in pts]
                        st.caption(f"T → k ({DATA_UNITS[int(SI)]}) · " + " | ".join(pairs))
                chosen.append((lname, def_th, pts))
                pth = float(preset[3][idx]) if (preset and preset[2] == lining_id and idx < len(preset[3])) else float(def_th)
                thick.append(num(f"{idx+1}. {lname} thickness", "thk", pth, 0.1, None, 0.5, 5.0,
                                 f"th_{K}_{lining_id}_{idx}"))

        with tab_c:
            t1 = num("Hot face temperature", "temp", float(preset[7]) if preset else 2000.0,
                     -200.0, 4000.0, 25.0, 10.0, f"t1_{K}")
            t0 = num("Ambient temperature", "temp", float(preset[5]) if preset else 100.0,
                     -100.0, 500.0, 5.0, 2.0, f"t0_{K}")
            wind = num("Wind speed", "wind", float(preset[6]) if preset else 0.0,
                       0.0, 150.0, 1.0, 0.5, f"wind_{K}")
            eps = st.slider("Shell emissivity (ε)", 0.05, 1.00,
                            float(preset[4]) if preset else 0.80, 0.05, key=f"eps_{K}")

    try:
        if problems:
            raise ValueError(" ".join(problems))
        polys = [k_poly(points) for _,_,points in chosen]
        t_prof, q_flux, ke_list, R_list, h_tot, hr, hc, iters = solve_api985(geom, d, lining_id, thick, eps, t0, wind, t1, polys)
        for i, pts in manual.items():
            ends = t_prof[i:i+2]
            roots = np.roots(np.polyder(polys[i]))
            checks = list(ends) + [r.real for r in roots if np.isreal(r) and min(ends) < r.real < max(ends)]
            if not np.all(polys[i](checks) > 0):
                raise ValueError(f"Layer {i+1}: fitted k must be positive throughout the layer.")
            if min(ends) < pts[0][0]-1e-7 or max(ends) > pts[-1][0]+1e-7:
                st.warning(f"Layer {i+1}: extrapolation beyond entered temperatures.")
        render_solution_details(geom, d, lining_id, thick, t0, t1, t_prof, q_flux, ke_list, R_list, h_tot, hr, hc, SI, chosen if lining_id == "custom" or chosen != layers_info else None)
        if preset and lining_id != "custom" and chosen == layers_info:
            u = get_unit_converters(SI)
            ts = float(t_prof[-1])
            ok = abs(ts - preset[8]) <= 2 and abs(q_flux - preset[9]) <= 3
            icon = "✅" if ok else "⚠️"
            st.markdown(
                f'<div class="chk">{icon} Table A.8 target: {u["T"](preset[8]):.0f} {u["U_T"]} · {u["Q"](preset[9]):.0f} {u["U_Q"]} '
                f'&nbsp;|&nbsp; calculated: {u["T"](ts):.0f} {u["U_T"]} · {u["Q"](q_flux):.0f}</div>',
                unsafe_allow_html=True,
            )
    except Exception as e:
        st.error(f"⚠️ {e}")


# ==========================================
# TAB 2: REVERSE DESIGNER (Evolutionary Optimizer)
# ==========================================
with main_tab_rev:
    st.markdown(
        "Enter your vessel geometry, operating conditions, and **maximum allowable shell temperature**. "
        "The **Differential Evolution (DE)** optimizer will search layer thicknesses and permitted materials and layer "
        "thicknesses to find optimal designs categorized by **Thermal Performance**, **Minimum Thickness**, and **Balanced Design**."
    )

    with st.expander("🎯 Design Requirements & Evolutionary Settings", expanded=True):
        rtab_geom, rtab_cond, rtab_adv = st.tabs([
            "📐 Shape & Dimensions",
            "🌡️ Conditions & Target",
            "🧬 Advanced & Layer Constraints"
        ])

        with rtab_geom:
            r_geom_label = st.selectbox("Equipment type", list(GEOM_LABELS.values()), index=0, key="rev_geom")
            r_geom = LABEL_TO_GEOM[r_geom_label]
            r_d = {}
            if r_geom in ("hcyl", "vcyl", "sphere"):
                r_d["D"] = num("Shell inside diameter", "len", 8.0, 0.5, None, 0.5, 0.1, "rev_D")
            if r_geom in ("vcyl", "wall"):
                r_d["h"] = num("Height", "len", 30.0, 0.5, None, 1.0, 0.5, "rev_h")
            if r_geom in ("wall", "roof", "floor"):
                r_d["l"] = num("Length in wind direction", "len", 30.0, 0.5, None, 1.0, 0.5, "rev_l")
            if r_geom in ("roof", "floor"):
                r_d["w"] = num("Width", "len", 6.0, 0.5, None, 1.0, 0.5, "rev_w")

        with rtab_cond:
            col_c1, col_c2 = st.columns(2)
            with col_c1:
                r_t1 = num("Hot face temperature", "temp", 2000.0, 100.0, 3000.0, 25.0, 10.0, "rev_t1")
                r_t0 = num("Ambient temperature", "temp", 100.0, -100.0, 500.0, 5.0, 2.0, "rev_t0")
                r_wind = num("Wind speed", "wind", 0.0, 0.0, 150.0, 1.0, 0.5, "rev_wind")
            with col_c2:
                r_target_ts = num("Target MAX shell temperature", "temp", 280.0, -50.0, 1500.0, 5.0, 2.0, "rev_target_ts")
                r_eps = st.slider("Shell emissivity (ε)", 0.05, 1.00, 0.80, 0.05, key="rev_eps")

        with rtab_adv:
            col_a1, col_a2 = st.columns(2)
            with col_a1:
                r_max_total = num("Max allowable total lining thickness", "thk", 18.0, 1.0, 60.0, 0.5, 10.0, "rev_max_tot")
            with col_a2:
                step_options_us = {
                    "Continuous (exact)": 0.0,
                    "0.25 in. (~6.4 mm)": 0.25,
                    "0.50 in. (~12.7 mm)": 0.50,
                    "1.00 in. (~25.4 mm)": 1.00,
                }
                step_label = st.selectbox("Practical thickness rounding increment", list(step_options_us.keys()), index=1)
                r_step_inc = step_options_us[step_label]
                r_pop = st.slider("DE Population size", 12, 50, 24, 4)
                r_gens = st.slider("DE Generations", 15, 80, 35, 5)

            source = st.selectbox("Material source",["api","company","custom"],
                                  format_func={"api":"API 985","company":"Company JSON","custom":"Custom k_eff"}.get)
            count_rev = st.number_input("Number of layers",1,5,3,step=1)
            lib = library() if source == "api" else []
            if source == "company":
                file = st.file_uploader("Company materials (SI JSON)",type="json")
                st.caption("Provide minC, maxC and one constant or at least four [°C, W/(m·K)] points. Format example only.")
                st.code('[{"name":"Demo","group":"Castable","minC":0,"maxC":1200,"points":[[0,1.2]]}]')
                if file:
                    try:
                        lib = library(json.loads(file.getvalue()))
                    except (ValueError,KeyError,TypeError,OverflowError) as err:
                        st.error(f"Invalid company data. {err}")
            groups = list(dict.fromkeys(m["group"] for m in lib))
            st.caption("Hot face → shell. Fixed thickness overrides rounding. Custom k is a constant design target. Both layer faces must satisfy operating limits.")
            limits = []
            for i in range(count_rev):
                with st.expander(f"Layer {i+1}"+(" · Hot face" if i==0 else "")+(" · Shell" if i==count_rev-1 else ""),expanded=True):
                    small = num("Minimum thickness","thk",1.,.01,None,.25,5.,f"rev_min_{i}")
                    fixed = None
                    if st.checkbox("Lock thickness",key=f"lock_{i}"):
                        fixed = num("Fixed thickness","thk",max(2.,small),.01,None,.25,5.,f"rev_fix_{i}")
                    l = dict(min=small,fixed=fixed)
                    if source=="custom":
                        l["lo"] = num("Min k_eff","k",.6,.0001,None,.1,.01,f"lo_{i}")
                        l["hi"] = num("Max k_eff","k",4.,.0001,None,.1,.01,f"hi_{i}")
                        l["cold"] = num("Min service","temp",0.,-459.,None,10.,5.,f"cold_{i}")
                        l["hot"] = num("Max service","temp",2500.,-459.,None,10.,5.,f"hot_{i}")
                    else:
                        selected = []
                        default = "Castable" if i==0 else "Insulation board" if i==count_rev-1 else "Insulating castable"
                        for g in groups:
                            ms = [m for m in lib if m["group"]==g]
                            if st.checkbox(g+" · "+", ".join(m["name"] for m in ms),value=source=="company" or g==default,
                                           key=f"group_{source}_{count_rev}_{i}_{g}"):
                                selected.extend(ms)
                        l["options"] = selected
                    limits.append(l)

    params = (r_geom,r_d,r_eps,r_t0,r_wind,r_t1,r_target_ts,r_max_total,r_step_inc,limits,source,r_pop,r_gens)
    signature = repr(params)
    if st.button("🚀 Run Evolutionary Optimization",type="primary"):
        st.session_state.pop("design_results",None)
        try:
            with st.spinner("Checking thermal profiles and constraints…"):
                st.session_state["design_results"] = (signature,run_evolutionary_design(*params))
        except ValueError as err:
            st.error(str(err))
    if st.session_state.get("design_results",(None,))[0]==signature:
        categories,ranked_list,qlim,required,klim = st.session_state["design_results"][1]
        ctx_target_ts = r_target_ts
        u = get_unit_converters(SI)
        T,LEN,Q = u["T"],u["LEN"],u["Q"]
        U_T,U_LEN,U_Q = u["U_T"],u["U_LEN"],u["U_Q"]
        st.write(f"At shell limit · q″ {Q(qlim):.4g} {U_Q} · Required lining R {u['RR'](required):.5g} {u['U_R']} · Equivalent k ceiling at {LEN(r_max_total):.5g} {U_LEN} = {u['KE'](klim):.5g} {u['U_K']}")
        st.markdown('<div class="sec">🏆 Categorized Optimal Designs</div>', unsafe_allow_html=True)

        cat_meta = [
            ("thermal", "🔥 Best Thermal Performance", "Least heat loss found", "#e4572e"),
            ("thickness", "📏 Minimum Thickness", "Least total thickness found", "#2e9e6b"),
            ("balanced", "⚖️ Balanced Design", "Normalized trade-off (Heat Loss vs. Thickness)", "#3b82f6"),
        ]

        cards_html = '<div class="cat-grid">'
        for c_key, c_title, c_sub, c_color in cat_meta:
            sol = categories[c_key]
            l_names = [m["name"] for m in sol["mats"]]
            th_str = " + ".join(
                f"{LEN(v):{'.0f' if SI else '.2f'}} {U_LEN} ({nm})"
                for v, nm in zip(sol["thick"], l_names)
            )
            feas_badge = "✅ Meets Target"
            cards_html += f"""
<div class="cat-card" style="border-top: 4px solid {c_color}">
  <div class="badge" style="color:{c_color}">{c_title} · {feas_badge}</div>
  <div class="title">{count_rev} layers · {source.upper()}</div>
  <div class="stat">
    <b>Shell Temp:</b> {T(sol['ts']):.1f} {U_T} (Target ≤ {T(ctx_target_ts):.0f} {U_T})<br>
    <b>Heat Loss:</b> {Q(sol['q']):,.0f} {U_Q}<br>
    <b>Total Thickness:</b> {LEN(sol['total_thick']):{'.0f' if SI else '.2f'}} {U_LEN}<br>
    <b>Layers:</b> {th_str}
  </div>
</div>"""
        cards_html += "</div>"
        st.markdown(cards_html, unsafe_allow_html=True)

        # Ranked Solutions Table
        st.markdown('<div class="sec">📊 Ranked Evolutionary Solutions</div>', unsafe_allow_html=True)
        rows = []
        for s in ranked_list:
            l_names = [m["name"] for m in s["mats"]]
            layers_desc = " | ".join(
                f"{nm}: {LEN(v):{'.0f' if SI else '.2f'}} {U_LEN}"
                for nm, v in zip(l_names, s["thick"])
            )
            tags = [name.title() for name,row in categories.items() if row["rank"]==s["rank"]]
            rows.append({
                "Rank": s["rank"],
                "Category": ", ".join(tags) if tags else "✅ Feasible",
                "Lining System": source.upper(),
                f"Layer Thicknesses ({U_LEN})": layers_desc,
                f"Total Thickness ({U_LEN})": round(LEN(s["total_thick"]), 1 if SI else 2),
                f"Shell Temp ({U_T})": round(T(s["ts"]), 1),
                f"Heat Loss ({U_Q})": round(Q(s["q"]), 0),
                "Balanced Score": round(s["balanced_score"], 3),
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Interactive Profile Inspector
        st.markdown('<div class="sec">🔍 Inspect Solution Temperature Profile & Layer Breakdown</div>', unsafe_allow_html=True)
        labels = {**{f"{name.title()} · #{s['rank']}":s for name,s in categories.items()},
                  **{f"Rank #{s['rank']}":s for s in ranked_list}}
        selected = st.selectbox("Inspect design",list(labels))
        s = labels[selected]
        st.caption(f"{source.upper()} · {r_geom_label} · Hot face {T(r_t1):.5g} {U_T} · Ambient {T(r_t0):.5g} {U_T} · Wind {to_si('wind',r_wind) if SI else r_wind:.4g} {'m/s' if SI else 'mph'} · ε {r_eps:.3g}")
        st.write(f"Equivalent k {u['KE'](s['equiv']):.5g} {u['U_K']} · Shell margin {u['DT'](r_target_ts-s['ts']):.4g} {u['U_DT']}")
        if r_geom not in ("hcyl","vcyl"):
            area = pi*r_d["D"]**2 if r_geom=="sphere" else r_d["l"]*(r_d["h"] if r_geom=="wall" else r_d["w"])
            st.write(f"Heat loss over modeled surface {Q(s['q'])*area*(FT_M**2 if SI else 1):.5g} {'W' if SI else 'Btu/h'}")
        profile = []
        for i,m in enumerate(s["mats"]):
            hot,cold = s["t_prof"][i:i+2]
            pts = m["points"]
            profile.append({"Layer":i+1,"Material":m["name"],"Family":m["group"],
                f"Thickness {U_LEN}":LEN(s["thick"][i]),f"Hot {U_T}":T(hot),f"Cold {U_T}":T(cold),
                f"Mean {U_T}":T((hot+cold)/2),f"k_eff {u['U_K']}":u["KE"](s["ke_list"][i]),
                "Requested k":f"{u['KE'](limits[i]['lo']):.5g}–{u['KE'](limits[i]['hi']):.5g}" if source=="custom" else "—",
                f"Min {U_T}":None if source=="api" else T(m["low"]),f"Max {U_T}":T(m["high"]),
                f"Hot margin {u['U_DT']}":u["DT"](m["high"]-hot),"R %":100*s["R_list"][i]/sum(s["R_list"]),
                "Extrapolated":bool(len(pts)>1 and (hot>pts[-1][0]+1e-7 or cold<pts[0][0]-1e-7))})
        st.dataframe(pd.DataFrame(profile),hide_index=True)
        st.caption("Thermal screening only. API limits are model assumptions. Verify extrapolation, service ratings, atmosphere, load, anchoring and installation.")
        render_solution_details(r_geom,r_d,"custom",s["thick"],r_t0,r_t1,s["t_prof"],s["q"],s["ke_list"],
                                s["R_list"],s["h_tot"],s["hr"],s["hc"],SI,[(m["name"],0,[]) for m in s["mats"]])

st.session_state["_unit_reg"] = _unit_reg
