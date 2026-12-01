import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
    "vol_pctl_max": (0.70, 0.98, "float"),
}


def indicators(df_a, df_b, z_n, z_entrada, z_salida, hold_max, vol_pctl_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    norm_a = log_a - log_a.shift(z_n)
    norm_b = log_b - log_b.shift(z_n)

    spread = norm_a - norm_b

    media = spread.rolling(window=z_n, min_periods=z_n).mean()
    sigma = spread.rolling(window=z_n, min_periods=z_n).std(ddof=0)

    z = (spread - media) / sigma.replace(0.0, np.nan)

    ret_a = log_a.diff()
    vol_real = ret_a.rolling(window=z_n, min_periods=z_n).std(ddof=0)

    vol_rank = vol_real.rolling(window=z_n, min_periods=z_n).rank(pct=True)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["norm_a"] = norm_a
    out["norm_b"] = norm_b
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["vol_real"] = vol_real
    out["vol_rank"] = vol_rank

    return out


def generate_signals(df_a, df_b, z_n, z_entrada, z_salida, hold_max, vol_pctl_max):
    ind = indicators(df_a, df_b, z_n, z_entrada, z_salida, hold_max, vol_pctl_max)
    z = ind["z"]
    vol_rank = ind["vol_rank"]

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    valid = z.notna() & vol_rank.notna()
    vol_ok = vol_rank < vol_pctl_max

    cond_entrada_largo = valid & vol_ok & (z < -z_entrada)
    cond_entrada_corto = valid & vol_ok & (z > z_entrada)
    cond_salida_z = valid & (z.abs() <= z_salida)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    salida_z_vals = cond_salida_z.values
    entrada_largo_vals = cond_entrada_largo.values
    entrada_corto_vals = cond_entrada_corto.values

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if posicion == 0:
            if entrada_largo_vals[i]:
                posicion = 1
                barras_en_pos = 0
                el[i] = True
            elif entrada_corto_vals[i]:
                posicion = -1
                barras_en_pos = 0
                ec[i] = True
        else:
            barras_en_pos += 1
            debe_salir = salida_z_vals[i] or (barras_en_pos >= hold_max)
            if debe_salir:
                if posicion == 1:
                    sl[i] = True
                else:
                    sc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto