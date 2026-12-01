import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _residual(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    residual = (log_a - log_b).reindex(df_a.index)
    return residual


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    residual = _residual(df_a, df_b)

    media = residual.rolling(window=lookback, min_periods=lookback).mean()
    desv = residual.rolling(window=lookback, min_periods=lookback).std(ddof=0)

    z = (residual - media) / desv

    subiendo = residual.diff() > 0
    bajando = residual.diff() < 0

    cae_2 = bajando & bajando.shift(1).fillna(False)
    sube_2 = subiendo & subiendo.shift(1).fillna(False)

    out = pd.DataFrame(index=df_a.index)
    out["residual"] = residual
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["cae_2barras"] = cae_2
    out["sube_2barras"] = sube_2

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max)
    z = ind["z"]

    entradas_largo = (z < -z_entry) & ind["cae_2barras"]
    entradas_corto = (z > z_entry) & ind["sube_2barras"]

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    n = len(df_a.index)
    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    long_entry_arr = entradas_largo.to_numpy()
    short_entry_arr = entradas_corto.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    long_final = np.zeros(n, dtype=bool)
    short_final = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        z_valido = not np.isnan(zi)

        if posicion == 0:
            if long_entry_arr[i]:
                posicion = 1
                barras_en_pos = 0
                long_final[i] = True
            elif short_entry_arr[i]:
                posicion = -1
                barras_en_pos = 0
                short_final[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            salir = (z_valido and zi >= -z_exit) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = (z_valido and zi <= z_exit) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo_final = pd.Series(long_final, index=df_a.index)
    salidas_largo_final = pd.Series(salidas_largo, index=df_a.index)
    entradas_corto_final = pd.Series(short_final, index=df_a.index)
    salidas_corto_final = pd.Series(salidas_corto, index=df_a.index)

    return (
        entradas_largo_final,
        salidas_largo_final,
        entradas_corto_final,
        salidas_corto_final,
    )