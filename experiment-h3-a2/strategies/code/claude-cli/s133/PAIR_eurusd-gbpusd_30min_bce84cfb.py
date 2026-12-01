import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 800, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "max_hold": (10, 200, "int"),
    "vol_lookback": (300, 1500, "int"),
}


def _compute_core(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    cov = log_a.rolling(ventana).cov(log_b)
    var_b = log_b.rolling(ventana).var()
    beta = cov / var_b

    residuo = log_a - beta * log_b
    media = residuo.rolling(ventana).mean()
    desv = residuo.rolling(ventana).std()

    z = (residuo - media) / desv

    return log_a, log_b, beta, residuo, media, desv, z


def indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold, vol_lookback):
    log_a, log_b, beta, residuo, media, desv, z = _compute_core(df_a, df_b, ventana)

    desv_rank = desv.rolling(vol_lookback).rank(pct=True)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["beta"] = beta
    out["residuo"] = residuo
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_rank"] = desv_rank
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, max_hold, vol_lookback):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, max_hold, vol_lookback)
    z = ind["z"]
    desv_rank = ind["desv_rank"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    rank_vals = desv_rank.to_numpy()

    # No entrar si la volatilidad rodante del residuo está en su decil superior
    vol_ok = ~(rank_vals > 0.9)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        vok = vol_ok[i]

        if np.isnan(zi) or np.isnan(rank_vals[i]):
            # sin datos suficientes, no se opera; si hay posición sigue corriendo el conteo
            if position != 0:
                bars_in_pos += 1
            continue

        if position == 0:
            if zi < -entry_z and vok:
                ent_l[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > entry_z and vok:
                ent_c[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= max_hold:
                sal_l[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < exit_z or bars_in_pos >= max_hold:
                sal_c[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(ent_l, index=idx)
    salidas_largo = pd.Series(sal_l, index=idx)
    entradas_corto = pd.Series(ent_c, index=idx)
    salidas_corto = pd.Series(sal_c, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto