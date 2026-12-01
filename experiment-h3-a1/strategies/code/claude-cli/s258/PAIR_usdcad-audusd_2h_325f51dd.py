import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "pct_disp": (0.3, 0.7, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, pct_disp, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b_inv = -np.log(close_b)

    spread = log_a - log_b_inv

    media = spread.rolling(z_n, min_periods=z_n).mean()
    desv = spread.rolling(z_n, min_periods=z_n).std()
    z = (spread - media) / desv.replace(0, np.nan)

    high_a, low_a, close_a_prev = df_a["high"], df_a["low"], close_a.shift(1)
    tr_a = pd.concat(
        [
            (high_a - low_a).abs(),
            (high_a - close_a_prev).abs(),
            (low_a - close_a_prev).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_a = tr_a.rolling(z_n, min_periods=z_n).mean()

    high_b, low_b, close_b_prev = df_b["high"], df_b["low"], close_b.shift(1)
    tr_b = pd.concat(
        [
            (high_b - low_b).abs(),
            (high_b - close_b_prev).abs(),
            (low_b - close_b_prev).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_b = tr_b.rolling(z_n, min_periods=z_n).mean()

    pct_rank_a = atr_a.rolling(z_n, min_periods=z_n).apply(
        lambda x: (x < x[-1]).mean(), raw=True
    )
    pct_rank_b = atr_b.rolling(z_n, min_periods=z_n).apply(
        lambda x: (x < x[-1]).mean(), raw=True
    )

    dispersion_ok = (pct_rank_a > pct_disp) & (pct_rank_b > pct_disp)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["pct_rank_a"] = pct_rank_a
    out["pct_rank_b"] = pct_rank_b
    out["dispersion_ok"] = dispersion_ok
    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, pct_disp, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, pct_disp, hold_max)
    z = ind["z"]
    dispersion_ok = ind["dispersion_ok"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    disp_vals = dispersion_ok.values
    valid = ~np.isnan(z_vals)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    entradas_largo_v = np.zeros(n, dtype=bool)
    salidas_largo_v = np.zeros(n, dtype=bool)
    entradas_corto_v = np.zeros(n, dtype=bool)
    salidas_corto_v = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if zi < -z_entrada and disp_vals[i]:
                posicion = 1
                barras_en_pos = 0
                entradas_largo_v[i] = True
            elif zi > z_entrada and disp_vals[i]:
                posicion = -1
                barras_en_pos = 0
                entradas_corto_v[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= z_salida or barras_en_pos >= hold_max:
                salidas_largo_v[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= z_salida or barras_en_pos >= hold_max:
                salidas_corto_v[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_v, index=idx)
    salidas_largo = pd.Series(salidas_largo_v, index=idx)
    entradas_corto = pd.Series(entradas_corto_v, index=idx)
    salidas_corto = pd.Series(salidas_corto_v, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto