"""Kelių sezonų analizė.

* Kiekvienam sezonui – to sezono pabaigos reitingai (paskutinė archyvo kopija, kai lyga dar buvo tame sezone).
* Gynybos sistemos efektas – sujungti visų sezonų likučiai (atributais nepaaiškinta komandos gynėjų dalis).
* Atributų svarba – visų sezonų žaidėjai kartu (efektyvumas standartizuotas sezono viduje).
* Kelių sezonų vertės reitingas – vertė per rungtynes, naujausias sezonas sveria dvigubai.
"""
import csv
import gzip
import io
import os

import numpy as np

import value

f = value.f


def season_players(se, cur_season, current_players, archive_index, archive_dir):
    if se == cur_season:
        return current_players
    days = [e["date"] for e in archive_index if e.get("season") == se]
    if not days:
        return current_players
    path = os.path.join(archive_dir, days[-1], "players.csv.gz")
    if not os.path.exists(path):
        return current_players
    rows = list(csv.DictReader(io.StringIO(gzip.open(path, "rt", encoding="utf-8").read())))
    for r in rows:
        for k, v in list(r.items()):
            if v in ("True", "true"):
                r[k] = True
            elif v in ("False", "false"):
                r[k] = False
        r["team"] = {"abbrName": r["teamAbbr"]} if r.get("teamAbbr") else None
    return rows


def pool_team_effect(vals):
    """vals: {se: value.build output}. Grąžina (komandos efektas, stabilumas tarp sezonų)."""
    pooled, per_season = {}, {}
    for se, v in vals.items():
        for t, lst in (v.get("_pooled") or {}).items():
            pooled.setdefault(t, []).extend(lst)
            per_season.setdefault(se, {})[t] = float(np.mean(lst)) if lst else 0.0
    eff = {t: sum(v) / (len(v) + 6) for t, v in pooled.items()}
    stab = None
    ss = sorted(per_season)
    if len(ss) >= 2:
        a, b = per_season[ss[-2]], per_season[ss[-1]]
        common = [t for t in a if t in b]
        if len(common) > 10:
            stab = round(float(np.corrcoef([a[t] for t in common], [b[t] for t in common])[0, 1]), 2)
    return eff, stab


def strip(v):
    v.pop("_pooled", None)
    for G, b in v.items():
        if isinstance(b, dict):
            b.pop("_xy", None)
    return v


def combine(vals, labels, myteam, team_eff=None, stability=None):
    """vals: {se(int): value.build output with _xy}. labels: {se: '2027 sezonas'}."""
    ses = sorted(vals)
    out = {"seasons": [labels[s] for s in ses], "sys": None}
    if team_eff:
        out["sys"] = dict(teams={t: round(float(e), 2) for t, e in sorted(team_eff.items(), key=lambda kv: -kv[1])}, stability=stability)
    groups = [G for G in value.ATT if all(G in vals[s] and "_xy" in vals[s][G] for s in ses)]
    rng = np.random.default_rng(1)
    for G in groups:
        xs = [vals[s][G]["_xy"] for s in ses]
        names = [n for n in xs[0]["names"] if all(n in x["names"] for x in xs)]
        Xs, ys, ws, seas = [], [], [], []
        for s, x in zip(ses, xs):
            cols = [x["names"].index(n) for n in names]
            y = np.asarray(x["y"], float)
            w = np.asarray(x["rel"], float)
            m = np.average(y, weights=w)
            sd = np.sqrt(np.average((y - m) ** 2, weights=w)) or 1
            Xs.append(np.asarray(x["X"], float)[:, cols])
            ys.append((y - m) / sd)
            ws.append(w)
            seas += [s] * len(y)
        X, y, w = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
        lam = max(3.0, len(y) * 0.05)
        beta = value.wridge(X, y, w, lam)
        cnt = np.zeros(len(names))
        B = 200
        for _ in range(B):
            ix = rng.integers(0, len(y), len(y))
            cnt[np.argsort(-value.wridge(X[ix], y[ix], w[ix], lam))[:3]] += 1
        # kiekvieno sezono atskiri svoriai – ar svarba stabili
        per = []
        for Xi, yi, wi in zip(Xs, ys, ws):
            per.append(value.wridge(Xi, yi, wi, max(3.0, len(yi) * 0.05)))
        agree = None
        if len(per) >= 2:
            agree = round(float(np.corrcoef(per[-2], per[-1])[0, 1]), 2)
        attrs = sorted([dict(attribute=value.NAMES.get(n, n), key=n, corr=round(value.wcorr(X[:, j], y, w), 2), weight=round(float(beta[j]), 3),
                             top3=int(round(100 * cnt[j] / B)), bySeason=[round(float(p[j]), 3) for p in per],
                             avg=round(float(np.average(X[:, j], weights=w)), 1)) for j, n in enumerate(names)], key=lambda a: -a["weight"])
        top = next((a for a in attrs if a["key"] not in ("age", "height", "weight")), attrs[0])
        j = names.index(top["key"])
        col = X[:, j]
        qs = np.unique(np.quantile(col, [.25, .5, .75], method="lower"))
        edges = [-1e9, *qs, 1e9]
        tiers = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mm = (col > lo) & (col <= hi)
            if mm.sum():
                lab = f"≤{hi:g}" if lo < -1e8 else (f">{lo:g}" if hi > 1e8 else f"{lo + 1:g}–{hi:g}")
                tiers.append(dict(tier=lab, n=int(mm.sum()), z=round(float(np.average(y[mm], weights=w[mm])), 2)))
        # kelių sezonų vertės reitingas
        latest = vals[ses[-1]][G]["players"]
        info = {p["player"]: p for p in latest}
        acc = {}
        for k, (s, x) in enumerate(zip(ses, xs)):
            wt = 2.0 if s == ses[-1] else 1.0
            for nm, pg, gm, tm in zip(x["who"], x["pgv"], x["games"], x["team"]):
                d = acc.setdefault(nm, dict(num=0.0, den=0.0, seasons={}, team=tm))
                d["num"] += wt * gm * pg
                d["den"] += wt * gm
                d["seasons"][labels[s][:4]] = dict(pg=round(float(pg), 2), games=int(gm))
                d["team"] = tm
        prev_info = {p["player"]: p for s in ses[:-1] for p in vals[s][G]["players"]}
        rows = []
        for nm, d in acc.items():
            if d["den"] <= 0:
                continue
            p = info.get(nm) or prev_info.get(nm)
            rows.append(dict(player=nm, pos=p["pos"] if p else "", team=(p or {}).get("nowTeam", d["team"]), age=(p or {}).get("age"),
                             ovr=(p or {}).get("ovr"), capHitM=(p or {}).get("capHitM"), perGame=round(d["num"] / d["den"], 2),
                             seasons=d["seasons"], nSeasons=len(d["seasons"]),
                             mine=((info.get(nm) or {}).get("mine", False))))
        # rikiuojam pagal vertę per rungtynes, bet tik su pakankamu rungtynių skaičiumi
        rows.sort(key=lambda r: -(r["perGame"] * min(1.0, sum(v["games"] for v in r["seasons"].values()) / 12)))
        for i, r in enumerate(rows):
            r["rank"] = i + 1
        out[G] = dict(n=int(len(y)), nBySeason=[int(len(v)) for v in ys], attrs=attrs, tierAttr=top["attribute"], tiers=tiers,
                      agree=agree, players=rows[:400])
    return out
