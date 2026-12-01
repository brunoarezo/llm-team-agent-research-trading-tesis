import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, z_n, z_entry, z_exit, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(window=z_n, min_periods=z_n).mean()
    desv = log_ratio.rolling(window=z_n, min_periods=z_n).std(ddof=0)

    z_score = (log_ratio - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z_score"] = z_score

    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entry, z_exit, hold_max)
    z = ind["z_score"]
    z_prev = z.shift(1)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()

    entradas_largo_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zv = z_vals[i]
        zpv = z_prev_vals[i]

        if np.isnan(zv) or np.isnan(zpv):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            cruce_fresco_largo = (zv < -z_entry) and (zpv >= -z_entry)
            cruce_fresco_corto = (zv > z_entry) and (zpv <= z_entry)

            if cruce_fresco_largo and not cruce_fresco_corto:
                entradas_largo_vals[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cruce_fresco_corto and not cruce_fresco_largo:
                entradas_corto_vals[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = abs(zv) <= z_exit
            salir_por_tiempo = barras_en_pos >= hold_max

            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo_vals[i] = True
                else:
                    salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=idx)
    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto = pd.Series(entradas_corto_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto