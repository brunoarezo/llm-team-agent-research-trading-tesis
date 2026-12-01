import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ancla_n": (60, 300, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "z_salida": (0.1, 1.2, "float"),
    "vol_pctl_max": (0.55, 0.95, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, ancla_n, z_entrada, z_salida, vol_pctl_max, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    ancla = log_ratio.rolling(window=ancla_n, min_periods=ancla_n).mean()
    residuo = log_ratio - ancla
    resid_std = residuo.rolling(window=ancla_n, min_periods=ancla_n).std()

    z = residuo / resid_std

    vol_rank = resid_std.rolling(window=250, min_periods=50).rank(pct=True)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["ancla"] = ancla
    out["residuo"] = residuo
    out["resid_std"] = resid_std
    out["z"] = z
    out["vol_rank"] = vol_rank
    out["regimen_ok"] = vol_rank < vol_pctl_max

    return out


def generate_signals(df_a, df_b, ancla_n, z_entrada, z_salida, vol_pctl_max, hold_max):
    ind = indicators(df_a, df_b, ancla_n, z_entrada, z_salida, vol_pctl_max, hold_max)

    z = ind["z"]
    regimen_ok = ind["regimen_ok"].fillna(False)

    z_valid = z.notna()

    entradas_largo = z_valid & regimen_ok & (z < -z_entrada)
    entradas_corto = z_valid & regimen_ok & (z > z_entrada)

    # Exclusividad estricta: si por algún borde numérico coincidieran, se descartan ambas.
    choque = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~choque
    entradas_corto = entradas_corto & ~choque

    salidas_largo = z_valid & (z >= -z_salida)
    salidas_corto = z_valid & (z <= z_salida)

    n = len(df_a)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_arr = salidas_largo.to_numpy()
    salidas_corto_arr = salidas_corto.to_numpy()

    out_entradas_largo = np.zeros(n, dtype=bool)
    out_salidas_largo = np.zeros(n, dtype=bool)
    out_entradas_corto = np.zeros(n, dtype=bool)
    out_salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 0:
            if entradas_largo_arr[i]:
                posicion = 1
                barras_en_pos = 0
                out_entradas_largo[i] = True
            elif entradas_corto_arr[i]:
                posicion = -1
                barras_en_pos = 0
                out_entradas_corto[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            if salidas_largo_arr[i] or barras_en_pos >= hold_max:
                out_salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if salidas_corto_arr[i] or barras_en_pos >= hold_max:
                out_salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    idx = df_a.index
    return (
        pd.Series(out_entradas_largo, index=idx),
        pd.Series(out_salidas_largo, index=idx),
        pd.Series(out_entradas_corto, index=idx),
        pd.Series(out_salidas_corto, index=idx),
    )