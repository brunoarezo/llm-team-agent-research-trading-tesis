import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_anclaje": (20, 220, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "hold_max": (4, 40, "int"),
    "s_min": (0.5, 1.5, "float"),
}

_S_MIN_WINDOW = 200


def _spread_stats(df_a, df_b, ventana_anclaje):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    r = np.log(close_a) - np.log(close_b)
    m = r.rolling(window=ventana_anclaje, min_periods=ventana_anclaje).mean()
    s = r.rolling(window=ventana_anclaje, min_periods=ventana_anclaje).std()
    z = (r - m) / s

    s_median = s.rolling(window=_S_MIN_WINDOW, min_periods=_S_MIN_WINDOW).median()

    r = r.rename("r")
    m = m.rename("m")
    s = s.rename("s")
    z = z.rename("z")
    s_median = s_median.rename("s_median")

    return idx, r, m, s, z, s_median


def indicators(df_a, df_b, ventana_anclaje, z_entrada, z_salida, hold_max, s_min):
    idx, r, m, s, z, s_median = _spread_stats(df_a, df_b, ventana_anclaje)

    filtro_vol = s >= (s_min * s_median)
    filtro_vol = filtro_vol.rename("filtro_vol")

    out = pd.concat([r, m, s, z, s_median, filtro_vol], axis=1)
    out.index = idx
    return out


def generate_signals(df_a, df_b, ventana_anclaje, z_entrada, z_salida, hold_max, s_min):
    idx, r, m, s, z, s_median = _spread_stats(df_a, df_b, ventana_anclaje)

    filtro_vol = (s >= (s_min * s_median)).to_numpy()
    z_vals = z.to_numpy()
    valid = (~np.isnan(z_vals)) & (~np.isnan(s_median.to_numpy()))

    n = len(idx)
    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barra_entrada = -1

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]
        ok = bool(filtro_vol[i])

        if posicion == 0:
            if ok and zi <= -z_entrada:
                entradas_largo[i] = True
                posicion = 1
                barra_entrada = i
            elif ok and zi >= z_entrada:
                entradas_corto[i] = True
                posicion = -1
                barra_entrada = i
        elif posicion == 1:
            barras_en_pos = i - barra_entrada
            if abs(zi) <= z_salida or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barra_entrada = -1
        elif posicion == -1:
            barras_en_pos = i - barra_entrada
            if abs(zi) <= z_salida or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barra_entrada = -1

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto