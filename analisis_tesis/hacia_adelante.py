"""H4-B2: test hacia adelante según PREREG-FORWARD (commit 11efc56).

Re-ejecuta cada estrategia con su código y parámetros congelados hasta el corte, verifica
que el prefijo coincida con la serie con la que se juzgó y mide la ventana posterior.

Uso: python analisis_tesis/hacia_adelante.py [--hilos 6]
Escribe analisis_tesis/salida_h4/adelante_*.csv
"""
from __future__ import annotations

import argparse
import io
import json
import sqlite3
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
OUT = Path(__file__).parent / "salida_h4"
CORTE = pd.Timestamp("2026-11-28 00:00")
SEMILLA = 20261129
FUENTES = {
    "control": (REPO / "experiment-claude", "claude-cli"),
    "mesa": (REPO / "mesa" / "experiment-mesa", "claude-mesa"),
}
MEMORIA = {"xauusd", "btcusd", "ndx"}


def candidatas():
    filas = []
    for brazo, (d, team) in FUENTES.items():
        c = sqlite3.connect(f"file:{d / 'experiment.db'}?mode=ro", uri=True)
        q = ("select s.id, s.status, s.symbol, s.timeframe, s.best_params, s.code_file,"
             " b.returns_file from strategies s join backtest_results b on b.strategy_id=s.id"
             " and b.phase='outsample' where s.team=? and b.returns_file is not null"
             " and s.best_params is not null and s.code_file is not null")
        df = pd.DataFrame(c.execute(q, (team,)).fetchall(),
                          columns=["id", "status", "symbol", "timeframe", "params", "code", "rf"])
        df["brazo"], df["base"] = brazo, str(d)
        apr = df[df.status == "ACTIVE"]
        rech = df[df.status != "ACTIVE"]
        if brazo == "control":
            rech = rech.sample(n=min(400, len(rech)), random_state=SEMILLA)
        filas.append(pd.concat([apr, rech]))
    return pd.concat(filas, ignore_index=True)


def una(fila: dict):
    from team_agent.data.market_data import load
    from team_agent.seguimiento.reejecucion import Aprobada, reejecutar
    base = Path(fila["base"])
    try:
        orig = pd.read_parquet(base / fila["rf"].replace("\\", "/"))["return"]
        stop = base / "backtests" / fila["id"] / "stop.json"
        a = Aprobada(id=fila["id"], simbolo=fila["symbol"], timeframe=fila["timeframe"],
                     params=json.loads(fila["params"]),
                     codigo=(base / fila["code"].replace("\\", "/")).read_text("utf-8"),
                     fuente="broker", base=base,
                     stop_atr=json.loads(stop.read_text("utf-8"))["stop_atr"] if stop.exists() else None,
                     retornos_originales=orig)
        r = reejecutar(a, CORTE, load)
        if not r.se_guarda:
            return {"id": fila["id"], "brazo": fila["brazo"], "veredicto": r.veredicto}
        fwd = r.retornos[r.retornos.index > orig.index[-1]]
        diaria = fwd.resample("1D").sum()
        diaria = diaria[diaria.index.dayofweek < 5]
        o_d = orig.resample("1D").sum()
        o_d = o_d[o_d.index.dayofweek < 5]
        n = len(diaria)
        sd = diaria.std(ddof=1)
        return {"id": fila["id"], "brazo": fila["brazo"], "veredicto": r.veredicto,
                "aprobada": fila["status"] == "ACTIVE", "symbol": fila["symbol"], "dias": n,
                "ret_total": float(diaria.sum()),
                "t_fwd": float(diaria.mean() / sd * np.sqrt(n)) if n >= 10 and sd > 0 else np.nan,
                "sharpe_fwd": float(diaria.mean() / sd * np.sqrt(252)) if n >= 10 and sd > 0 else np.nan,
                "vol_oos": float(o_d.std(ddof=1)),
                "serie": diaria.to_json(date_format="iso")}
    except Exception as exc:  # noqa: BLE001
        return {"id": fila["id"], "brazo": fila["brazo"], "veredicto": f"error: {type(exc).__name__}: {str(exc)[:80]}"}


def bench(symbols, idx):
    from team_agent.data.market_data import load
    rs = []
    for s in sorted(symbols):
        for p in s.split("-")[:1]:
            px = load(p, "1h", source="broker")["close"]
            d = px.resample("1D").last().dropna()
            r = d.pct_change()
            rs.append(r.rename(p))
    b = pd.concat(rs, axis=1).mean(axis=1)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hilos", type=int, default=6)
    a = ap.parse_args()
    cand = candidatas()
    print(cand.groupby(["brazo", cand.status == "ACTIVE"]).size())
    cache = OUT / "adelante_crudo.pkl"
    if cache.exists():
        df = pd.read_pickle(cache)
    else:
        with ProcessPoolExecutor(a.hilos) as ex:
            res = list(ex.map(una, cand.to_dict("records"), chunksize=4))
        df = pd.DataFrame(res)
        df.to_pickle(cache)
    print(df.veredicto.value_counts().to_string())
    ok = df[df.veredicto.isin(["identica", "solo_ultima_barra"]) & df.t_fwd.notna()].copy()
    defl = pd.read_csv(OUT / "deflacion_por_estrategia.csv")[["brazo", "id", "p_real", "p_fwd_pos"]]
    ok = ok.merge(defl, on=["brazo", "id"], how="left")
    ok.drop(columns=["serie"]).to_csv(OUT / "adelante_por_estrategia.csv", index=False)
    df[~df.index.isin(ok.index)].drop(columns=["serie"], errors="ignore").to_csv(
        OUT / "adelante_excluidas.csv", index=False)

    r = {}
    # 1. predicción de B1
    for (b, apr), g in ok.groupby(["brazo", "aprobada"]):
        k, n = int((g.ret_total > 0).sum()), len(g)
        lo, hi = stats.binomtest(k, n).proportion_ci()
        r[f"1_{b}_{'apr' if apr else 'rech'}"] = {
            "n": n, "positivas": k, "observado": k / n, "ic": [lo, hi],
            "predicho": float(g.p_fwd_pos.mean()), "dentro": bool(lo <= g.p_fwd_pos.mean() <= hi)}
    apr = ok[ok.aprobada]
    rho, p = stats.spearmanr(apr.p_real, apr.t_fwd)
    r["1_spearman_preal_tfwd_aprobadas"] = {"rho": rho, "p_una_cola": p / 2 if rho > 0 else 1 - p / 2}
    # 2. aprobadas vs rechazadas
    for b, g in ok.groupby("brazo"):
        u, p = stats.mannwhitneyu(g[g.aprobada].t_fwd, g[~g.aprobada].t_fwd, alternative="greater")
        r[f"2_{b}_apr_vs_rech"] = {"t_med_apr": g[g.aprobada].t_fwd.median(),
                                    "t_med_rech": g[~g.aprobada].t_fwd.median(), "p": p}
    # 3. mesa vs control (aprobadas)
    u, p = stats.mannwhitneyu(apr[apr.brazo == "mesa"].t_fwd, apr[apr.brazo == "control"].t_fwd)
    r["3_mesa_vs_control"] = {"t_med_mesa": apr[apr.brazo == "mesa"].t_fwd.median(),
                              "t_med_control": apr[apr.brazo == "control"].t_fwd.median(), "p": p}
    # 4. memorización
    mem = apr.symbol.str.split("-").apply(lambda xs: any(x in MEMORIA for x in xs))
    u, p = stats.mannwhitneyu(apr[mem].t_fwd, apr[~mem].t_fwd)
    r["4_memorizacion"] = {"n_mem": int(mem.sum()), "t_med_mem": apr[mem].t_fwd.median(),
                           "t_med_resto": apr[~mem].t_fwd.median(), "p": p}
    # 5. cartera vs benchmark
    rng = np.random.default_rng(SEMILLA)
    for b, g in apr.groupby("brazo"):
        series = pd.concat({i: pd.read_json(io.StringIO(s), typ="series") for i, s in
                            zip(g.id, ok.loc[g.index, "serie"])}, axis=1).fillna(0)
        cart = series.mean(axis=1)
        bm = bench(set(g.symbol), cart.index).reindex(cart.index).fillna(0)
        bm = bm * (cart.std() / bm.std())  # misma volatilidad (ver PREREG: escalado por vol)
        sh = lambda x: x.mean() / x.std() * np.sqrt(252)
        d = cart - bm
        boots = []
        n = len(d)
        for _ in range(5000):
            idx = np.concatenate([np.arange(s, min(s + 5, n)) for s in rng.integers(0, n, n // 5 + 1)])[:n]
            boots.append(sh(cart.iloc[idx]) - sh(bm.iloc[idx]))
        r[f"5_{b}_cartera"] = {"sharpe_cartera": sh(cart), "sharpe_bench": sh(bm),
                               "dif": sh(cart) - sh(bm), "ic": list(np.percentile(boots, [2.5, 97.5])),
                               "ret_cartera": float(cart.sum()), "dias": n}
    (OUT / "adelante_resultados.json").write_text(json.dumps(r, indent=1, default=float), "utf-8")
    print(json.dumps(r, indent=1, default=float))


if __name__ == "__main__":
    main()
