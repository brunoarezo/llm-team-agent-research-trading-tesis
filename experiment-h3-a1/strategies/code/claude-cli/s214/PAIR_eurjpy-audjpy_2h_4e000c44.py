import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (10, 80, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
    "trend_mult": (0.2, 1.0, "float"),
}


def indicators(df_a, df_b, z_win, z_entrada, z_salida, hold_max, trend_mult):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(z_win).mean()
    desv = spread.rolling(z_win).std()
    z = (spread - media) / desv

    win_larga = 4 * z_win
    media_larga = spread.rolling(win_larga).mean()
    desv_larga = spread.rolling(win_larga).std()
    deriva = (media - media_larga).abs()
    filtro_notrend = deriva < (trend_mult * desv_larga)

    spread_prev = spread.shift(1)
    retrocede_desde_abajo = spread > spread_prev  # el spread bajo ya deja de ampliarse
    retrocede_desde_arriba = spread < spread_prev  # el spread alto ya deja de ampliarse

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["media_larga"] = media_larga
    out["desv_larga"] = desv_larga
    out["deriva"] = deriva
    out["filtro_notrend"] = filtro_notrend
    out["retrocede_desde_abajo"] = retrocede_desde_abajo
    out["retrocede_desde_arriba"] = retrocede_desde_arriba
    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, hold_max, trend_mult):
    ind = indicators(df_a, df_b, z_win, z_entrada, z_salida, hold_max, trend_mult)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z = ind["z"].values
    filtro = ind["filtro_notrend"].values
    retro_abajo = ind["retrocede_desde_abajo"].values
    retro_arriba = ind["retrocede_desde_arriba"].values

    posicion = 0  # 0 sin posicion, 1 largo spread (largo A / corto B), -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        valido = (not np.isnan(zi)) and bool(filtro[i])

        if posicion == 0:
            if valido and (zi < -z_entrada) and retro_abajo[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and (zi > z_entrada) and retro_arriba[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if ((not np.isnan(zi)) and abs(zi) < z_salida) or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if ((not np.isnan(zi)) and abs(zi) < z_salida) or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = entradas_largo.reindex(df_a.index, fill_value=False)
    salidas_largo = salidas_largo.reindex(df_a.index, fill_value=False)
    entradas_corto = entradas_corto.reindex(df_a.index, fill_value=False)
    salidas_corto = salidas_corto.reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto