"""H4-B1: deflación a escala de fábrica (decisiones 0182, 0183).

PREGUNTA
    El laboratorio corrige por los ensayos del optimizador dentro de cada idea (DSR), pero
    no por las miles de ideas que el sistema probó. ¿Cuántas de las aprobadas son
    descubrimientos reales una vez descontada esa segunda capa de multiplicidad?

QUÉ HACE
    Sobre TODAS las estrategias que llegaron a tener serie fuera de muestra (control y mesa):
    1. Estadístico t del Sharpe fuera de muestra, con retornos diarios.
    2. N efectivo de pruebas: agrupamiento por correlación de retornos diarios, eligiendo
       el número de grupos que maximiza la silueta (la idea de ONC, López de Prado y
       Lewis 2019), más el ratio de participación de autovalores como contraste.
    3. Vara de Harvey, Liu y Zhu (2016): Bonferroni, Holm y BHY sobre N efectivo, y el t
       crítico correspondiente. Se informa cuántas aprobadas superan cada vara.
    4. Contracción empírica bayesiana: t_i ~ N(mu_i, 1), con mu = 0 con probabilidad pi0 y
       mu ~ N(m, s) si no. Se estima por máxima verosimilitud con todas las estrategias y
       se calcula P(mu_i > 0 | t_i) para cada aprobada. La suma es la cantidad esperada de
       aprobadas con Sharpe verdadero positivo: la PREDICCIÓN que contrasta el test hacia
       adelante (B2).
    5. Predictiva posterior: P(t hacia adelante > 0 | t) en una ventana de 50 días hábiles
       (p_fwd_pos), la predicción que fija PREREG-FORWARD para el contraste 1.

Uso: python analisis_tesis/deflacion_fabrica.py
Escribe analisis_tesis/salida_h4/deflacion_*.csv, prediccion_b1.json y
prediccion_hacia_adelante.json.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

REPO = Path(__file__).resolve().parents[1]
OUT = Path(__file__).parent / "salida_h4"
FUENTES = {
    "control": (REPO / "experiment-claude", "claude-cli"),
    "mesa": (REPO / "mesa" / "experiment-mesa", "claude-mesa"),
}
H1 = {"control": list(range(391, 421))}   # la mesa: sesiones limpias de H1 (abajo)
MESA_LIMPIAS = """select session_num from mesa_sessions m where termino='ok'
  and n_envios>=presupuesto and (select count(*) from strategies s where s.team='claude-mesa'
  and s.session_num=m.session_num)>=20"""
SEMILLA = 20261129
DIAS_ADELANTE = 50   # días hábiles de la ventana hacia adelante (PREREG-FORWARD, potencia)


def cargar():
    filas, series = [], {}
    for brazo, (d, team) in FUENTES.items():
        c = sqlite3.connect(f"file:{d / 'experiment.db'}?mode=ro", uri=True)
        h1 = H1.get(brazo) or [r[0] for r in c.execute(MESA_LIMPIAS)]
        q = ("select s.id, s.session_num, s.status, b.returns_file from strategies s join"
             " backtest_results b on b.strategy_id = s.id and b.phase = 'outsample'"
             " where s.team = ? and b.returns_file is not null")
        for sid, ses, status, rf in c.execute(q, (team,)):
            ruta = d / rf.replace("\\", "/")
            if not ruta.exists():
                continue
            r = pd.read_parquet(ruta)["return"]
            diaria = r.resample("1D").sum()
            diaria = diaria[diaria.index.dayofweek < 5]
            n = len(diaria)
            sd = diaria.std(ddof=1)
            t = float(diaria.mean() / sd * np.sqrt(n)) if sd > 0 and n > 20 else np.nan
            clave = f"{brazo}:{sid}"
            series[clave] = diaria
            filas.append({"clave": clave, "brazo": brazo, "id": sid, "sesion": ses,
                          "aprobada": status == "ACTIVE", "en_h1": ses in h1, "t": t,
                          "sharpe_anual": float(diaria.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
                          "dias": n})
    return pd.DataFrame(filas).dropna(subset=["t"]), series


def n_efectivo(series, claves, kmax=4000, semilla=SEMILLA):
    """Grupos por correlación (silueta) y ratio de participación de autovalores."""
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform
    from sklearn.metrics import silhouette_score

    m = pd.concat({k: series[k] for k in claves}, axis=1, sort=True).fillna(0.0)
    rho = np.nan_to_num(np.corrcoef(m.values.T), nan=0.0)
    np.fill_diagonal(rho, 1.0)
    ev = np.clip(np.linalg.eigvalsh(rho), 0, None)
    participacion = ev.sum() ** 2 / (ev ** 2).sum()
    dist = np.sqrt(np.clip(0.5 * (1 - rho), 0, None))
    np.fill_diagonal(dist, 0.0)
    z = linkage(squareform(dist, checks=False), method="average")
    mejor = (None, -1.0)
    for k in sorted(set(np.unique(np.geomspace(5, min(kmax, len(claves) - 1), 40).astype(int)))):
        lab = fcluster(z, k, criterion="maxclust")
        if len(set(lab)) < 2:
            continue
        s = silhouette_score(dist, lab, metric="precomputed")
        if s > mejor[1]:
            mejor = (len(set(lab)), s)
    return {"n": len(claves), "n_grupos_silueta": mejor[0], "silueta": mejor[1],
            "participacion_autovalores": float(participacion)}


def varas(n_ef, alfa=0.05):
    """t crítico (una cola) por Bonferroni; Holm y BHY se aplican sobre los p-valores."""
    return {"t_bonferroni": float(stats.norm.isf(alfa / n_ef)), "t_individual": float(stats.norm.isf(alfa))}


def holm_bhy(p, n_ef, alfa=0.05):
    """Ajustes con N efectivo como cantidad de pruebas (Harvey, Liu y Zhu 2016)."""
    p = np.asarray(p)
    orden = np.argsort(p)
    m = n_ef
    holm = np.zeros(len(p), bool)
    for rank, i in enumerate(orden):
        if p[i] <= alfa / (m - rank):
            holm[i] = True
        else:
            break
    c_m = np.sum(1.0 / np.arange(1, int(round(m)) + 1))
    bhy = np.zeros(len(p), bool)
    k_max = -1
    for rank, i in enumerate(orden):
        if p[i] <= (rank + 1) * alfa / (m * c_m):
            k_max = rank
    if k_max >= 0:
        bhy[orden[:k_max + 1]] = True
    return holm, bhy


def bayes_empirico(t):
    """Mezcla: mu = 0 (pi0) o mu ~ N(m, s). t | mu ~ N(mu, 1)."""
    t = np.asarray(t)

    def nll(th):
        pi0 = 1 / (1 + np.exp(-th[0])); m = th[1]; s = np.exp(th[2])
        f0 = stats.norm.pdf(t, 0, 1)
        f1 = stats.norm.pdf(t, m, np.sqrt(1 + s * s))
        return -np.sum(np.log(pi0 * f0 + (1 - pi0) * f1 + 1e-300))

    r = optimize.minimize(nll, x0=[1.0, 0.5, 0.0], method="Nelder-Mead",
                          options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
    pi0 = 1 / (1 + np.exp(-r.x[0])); m = r.x[1]; s = np.exp(r.x[2])
    return {"pi0": float(pi0), "m": float(m), "s": float(s)}


def p_positivo(t, par):
    """P(mu > 0 | t) bajo la mezcla ajustada."""
    pi0, m, s = par["pi0"], par["m"], par["s"]
    f0 = stats.norm.pdf(t, 0, 1)
    f1 = stats.norm.pdf(t, m, np.sqrt(1 + s * s))
    w1 = (1 - pi0) * f1 / (pi0 * f0 + (1 - pi0) * f1)
    v = 1 / (1 + 1 / (s * s)); mu_post = v * (t + m / (s * s))
    return w1 * stats.norm.sf(0, mu_post, np.sqrt(v))


def p_adelante_positivo(t, dias, par, dias_adelante=DIAS_ADELANTE):
    """P(t hacia adelante > 0 | t), predictiva posterior bajo la mezcla ajustada.

    El t de una ventana de dias_adelante días es mu * k + ruido N(0, 1), con
    k = sqrt(dias_adelante / dias). Si mu = 0 la probabilidad es 0,5; si no, se integra
    mu sobre su posterior normal.
    """
    pi0, m, s = par["pi0"], par["m"], par["s"]
    f0 = stats.norm.pdf(t, 0, 1)
    f1 = stats.norm.pdf(t, m, np.sqrt(1 + s * s))
    w1 = (1 - pi0) * f1 / (pi0 * f0 + (1 - pi0) * f1)
    v = 1 / (1 + 1 / (s * s)); mu_post = v * (t + m / (s * s))
    k = np.sqrt(dias_adelante / np.asarray(dias, float))
    return (1 - w1) * 0.5 + w1 * stats.norm.cdf(mu_post * k / np.sqrt(1 + v * k * k))


def main():
    OUT.mkdir(exist_ok=True)
    df, series = cargar()
    print(df.groupby(["brazo", "aprobada"]).agg(n=("t", "size"), t_medio=("t", "mean")).to_string())
    ne = n_efectivo(series, df.clave.tolist())
    print("N efectivo:", ne)
    n_ef = float(ne["n_grupos_silueta"])
    v = varas(n_ef)
    df["p"] = stats.norm.sf(df.t)
    df["holm"], df["bhy"] = holm_bhy(df.p.values, n_ef)
    df["pasa_bonferroni"] = df.t > v["t_bonferroni"]
    par = bayes_empirico(df.t.values)
    df["p_real"] = p_positivo(df.t.values, par)
    df["p_fwd_pos"] = p_adelante_positivo(df.t.values, df.dias.values, par)
    print("varas:", v, "mezcla:", par)

    resumen = []
    for (brazo, h1), g in df[df.aprobada].groupby(["brazo", "en_h1"]):
        resumen.append({"brazo": brazo, "solo_h1": h1, "aprobadas": len(g),
                        "t_mediano": g.t.median(), "pasan_t2": int((g.t > 2).sum()),
                        "pasan_bonferroni": int(g.pasa_bonferroni.sum()),
                        "pasan_holm": int(g.holm.sum()), "pasan_bhy": int(g.bhy.sum()),
                        "reales_esperadas": float(g.p_real.sum()),
                        "fraccion_real": float(g.p_real.mean())})
    rs = pd.DataFrame(resumen)
    print(rs.to_string(index=False))
    rs.to_csv(OUT / "deflacion_resumen.csv", index=False)
    df.drop(columns=["clave"]).to_csv(OUT / "deflacion_por_estrategia.csv", index=False)
    pred = {"n_estrategias": len(df), "n_efectivo": ne, "varas": v, "mezcla": par,
            "por_brazo": rs.to_dict("records"),
            "prediccion": ("Cada aprobada tiene una probabilidad p_real de Sharpe verdadero > 0; "
                           "B2 contrasta la suma (reales esperadas) contra la cantidad de "
                           "aprobadas con Sharpe hacia adelante > 0, y la correlación entre "
                           "p_real y el Sharpe hacia adelante.")}
    (OUT / "prediccion_b1.json").write_text(json.dumps(pred, indent=2, default=float),
                                            encoding="utf-8")
    # Predicción que contrasta PREREG-FORWARD (contraste 1): fracción con retorno positivo
    # en la ventana hacia adelante, por brazo y veredicto.
    fwd = {f"{brazo}_{'aprobadas' if aprobada else 'rechazadas'}":
           {"n": len(g), "esperadas_fwd_pos": round(float(g.p_fwd_pos.sum()), 1),
            "fraccion": round(float(g.p_fwd_pos.mean()), 3)}
           for (brazo, aprobada), g in df.groupby(["brazo", "aprobada"])}
    print("predicción hacia adelante:", fwd)
    (OUT / "prediccion_hacia_adelante.json").write_text(json.dumps(fwd, indent=1),
                                                        encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
