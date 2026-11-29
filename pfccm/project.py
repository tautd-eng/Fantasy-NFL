"""Kito sezono prognozė iš dviejų sezonų duomenų.

Kiekvienai pozicijai:
  1. Atributų modelis: efektyvumas ~ atributai (reitingai tos sezono pabaigos kopijos).
  2. Projekcijos svoriai išmokstami iš poros (ankstesnis sezonas -> paskutinis sezonas):
     paskutinio sezono efektyvumas ~ ankstesnio sezono efektyvumas + atributų prognozė (+ amžius).
     Taip modelis pats nusprendžia, kiek tikėti praėjusia produkcija, o kiek – atributais.
  3. Tie patys svoriai pritaikomi paskutiniam sezonui ir dabartiniams reitingams -> kito sezono prognozė.
Prognozuojama vertė per rungtynes = (prognozuotas efektyvumas − pakaitinis lygis) × žaidimo laikas (paskutinio sezono).
"""
import csv
import gzip
import io
import os

import numpy as np

import value

f = value.f


def wcorr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    vx, vy = np.average((x - mx) ** 2, weights=w), np.average((y - my) ** 2, weights=w)
    return float(np.average((x - mx) * (y - my), weights=w) / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else 0.0


def fit(X, y, w, lam):
    mu = np.average(X, 0, w)
    sd = np.sqrt(np.average((X - mu) ** 2, 0, w))
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    ym = np.average(y, weights=w)
    b = np.linalg.solve(Z.T @ (Z * w[:, None]) + lam * np.eye(Z.shape[1]), Z.T @ (w * (y - ym)))
    return (lambda Xn: ym + ((np.asarray(Xn, float) - mu) / sd) @ b), b / np.where(sd == 0, 1, sd)


def cv_r2(X, y, w, lam, k=5):
    n = len(y)
    if n < 15:
        return None
    idx = np.random.default_rng(1).permutation(n)
    pr = np.zeros(n)
    for j in range(k):
        te = idx[j::k]
        tr = np.setdiff1d(idx, te)
        pr[te] = fit(X[tr], y[tr], w[tr], lam)[0](X[te])
    ym = np.average(y, weights=w)
    return float(1 - np.average((y - pr) ** 2, weights=w) / np.average((y - ym) ** 2, weights=w))


def load_players(archive_dir, day):
    path = os.path.join(archive_dir, day, "players.csv.gz")
    if not os.path.exists(path):
        return None
    rows = list(csv.DictReader(io.StringIO(gzip.open(path, "rt", encoding="utf-8").read())))
    return {r["fullName"]: r for r in rows if str(r.get("isRetired")) not in ("True", "true")}


def attr_X(players_by_name, names, G):
    atts = value.ATT[G].split(",")
    return np.array([[f(players_by_name[n].get(a + "Rating")) for a in atts] + [f(players_by_name[n].get("height")), f(players_by_name[n].get("weight")),
                                                                                f(players_by_name[n].get("age"))] for n in names], float)


def build(blocks, current_players, archive_index, archive_dir, myteam):
    """blocks: {season_str: analysis block with 'value'}. current_players: API players list (current ratings)."""
    full = sorted([int(k) for k, b in blocks.items() if b.get("games", 0) >= 15 and b.get("value")])
    if len(full) < 2:
        return None
    prev, last = full[-2], full[-1]
    V0, V1 = blocks[str(prev)]["value"], blocks[str(last)]["value"]
    # reitingai sezono pabaigoje: paskutinė archyvo kopija, kai lyga dar buvo tame sezone
    snap_prev = [e["date"] for e in archive_index if e.get("season") == prev]
    R_prev = load_players(archive_dir, snap_prev[-1]) if snap_prev else None
    R_now = {p.get("fullName"): {**p, "teamAbbr": value.now_team(p)} for p in current_players if str(p.get("isRetired")) not in ("True", "true")}
    if not R_prev:
        return None
    out = {}
    for G in value.ATT:
        if G not in V0 or G not in V1:
            continue
        P0 = {p["player"]: p for p in V0[G]["players"]}
        P1 = {p["player"]: p for p in V1[G]["players"]}
        lam = max(3.0, len(P1) * 0.05)
        # 1) atributų modelis ankstesniam sezonui (be nutekėjimo: tos sezono pabaigos reitingai)
        n0 = [n for n in P0 if n in R_prev]
        if len(n0) < 20:
            continue
        X0 = attr_X(R_prev, n0, G)
        keep = X0.std(0) > 0
        a0, _ = fit(X0[:, keep], np.array([P0[n]["effAdj"] for n in n0]), np.array([P0[n]["rel"] for n in n0]), lam)
        ap0 = {n: float(v) for n, v in zip(n0, a0(X0[:, keep]))}
        # 2) projekcijos svoriai iš poros prev -> last
        both = [n for n in n0 if n in P1]
        if len(both) < 15:
            continue
        e0 = np.array([P0[n]["effAdj"] for n in both])
        e1 = np.array([P1[n]["effAdj"] for n in both])
        ap = np.array([ap0[n] for n in both])
        age = np.array([f(R_prev[n].get("age")) for n in both])
        w = np.minimum([P0[n]["rel"] for n in both], [P1[n]["rel"] for n in both])
        Xp = np.column_stack([e0, ap, age, (age - 27) ** 2])
        r2 = {"praeitas sezonas": cv_r2(Xp[:, [0]], e1, w, 2.0), "atributai": cv_r2(Xp[:, [1]], e1, w, 2.0),
              "abu": cv_r2(Xp[:, [0, 1]], e1, w, 2.0), "abu + amžius": cv_r2(Xp, e1, w, 2.0)}
        best = max(r2, key=lambda k: -9 if r2[k] is None else r2[k])
        cols = {"praeitas sezonas": [0], "atributai": [1], "abu": [0, 1], "abu + amžius": [0, 1, 2, 3]}[best]
        predictable = (r2[best] or 0) > 0.10
        proj_fn, beta = fit(Xp[:, cols], e1, w, 2.0)
        mean1 = float(np.average(e1, weights=w))
        # 3) atributų modelis paskutiniam sezonui su dabartiniais reitingais
        n1 = [n for n in P1 if n in R_now]
        X1 = attr_X(R_now, n1, G)
        keep1 = X1.std(0) > 0
        a1, _ = fit(X1[:, keep1], np.array([P1[n]["effAdj"] for n in n1]), np.array([P1[n]["rel"] for n in n1]), lam)
        repl = V1[G]["repl"]
        rows = []
        for n in n1:
            p1 = P1[n]
            apn = float(a1(attr_X(R_now, [n], G)[:, keep1])[0])
            agen = f(R_now[n].get("age")) + 1
            feats = np.array([[p1["effAdj"], apn, agen, (agen - 27) ** 2]])[:, cols]
            pe = float(proj_fn(feats)[0]) if predictable else mean1 + 0.3 * (p1["effAdj"] - mean1)
            # žaidimo laikas: paskutinio sezono (pakoreguotas) tempas
            denom = p1["effAdj"] - repl
            opg = (p1["perGame"] / denom) if abs(denom) > 1e-6 else (1.0 if G in ("EDGE", "DT", "LB", "CB", "S", "K") else p1["oppPg"])
            if not np.isfinite(opg) or opg <= 0:
                opg = 1.0 if G in ("EDGE", "DT", "LB", "CB", "S", "K") else p1["oppPg"]
            team = R_now[n].get("teamAbbr") or "FA"
            rows.append(dict(player=n, pos=p1["pos"], team=team,
                             age=int(agen), ovr=int(f(R_now[n].get("playerBestOvr"))), capHitM=round(f(R_now[n].get("capHit")) / 1e6, 2),
                             yearsLeft=int(f(R_now[n].get("contractYearsLeft"))), last=p1["effAdj"], attrPred=round(apn, 2), proj=round(pe, 2),
                             projPg=round((pe - repl) * opg, 2), lastRank=p1["rank"], games=p1["games"],
                             trend=round(pe - p1["effAdj"], 2), mine=team == myteam))
        rows.sort(key=lambda r: -r["projPg"])
        for i, r in enumerate(rows):
            r["projRank"] = i + 1
        out[G] = dict(prevSeason=prev, lastSeason=last, n=len(both), yoy=round(wcorr(e0, e1, w), 2), attrR=round(wcorr(ap, e1, w), 2),
                      r2={k: (None if v is None else round(v, 2)) for k, v in r2.items()}, model=best, predictable=predictable,
                      weights={["praeitas sezonas", "atributai", "amžius", "amžius²"][c]: round(float(b), 3) for c, b in zip(cols, beta)},
                      label=V1[G]["label"], repl=repl, players=rows)
    return out
