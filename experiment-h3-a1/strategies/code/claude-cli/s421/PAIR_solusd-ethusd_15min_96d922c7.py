import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_z": (20, 450, "int"),
    "z_entrada": (1.0, 4.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (4, 100, "int"),
}


def _spread_z(df_a, df_b, vent_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).reindex(df_a.index.union(df_b.index)).sort_index()
    spread = spread.loc[df_a.index.intersection(df_b.index)]
    media = spread.rolling(vent_z, min_periods=vent_z).mean()
    desv = spread.rolling(vent_z, min_periods=vent_z).std(ddof=0)
    z = (spread - media) / desv
    return spread, media, desv, z


def indicators(df_a, df_b, vent_z, z_entrada, z_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    spread, media, desv, z = _spread_z(df_a, df_b, vent_z)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["z_prev"] = z.shift(1)
    return out


def generate_signals(df_a, df_b, vent_z, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, vent_z, z_entrada, z_salida, hold_max)
    z_prev = ind["z_prev"]

    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z_prev.to_numpy()

    pos = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        zv = z_vals[i]
        if np.isnan(zv):
            continue

        if pos == 0:
            if zv < -z_entrada:
                pos = 1
                barras_en_pos = 0
                entradas_largo_arr[i] = True
            elif zv > z_entrada:
                pos = -1
                barras_en_pos = 0
                entradas_corto_arr[i] = True
        else:
            barras_en_pos += 1
            salir = (abs(zv) < z_salida) or (barras_en_pos >= hold_max)
            if salir:
                if pos == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                pos = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto