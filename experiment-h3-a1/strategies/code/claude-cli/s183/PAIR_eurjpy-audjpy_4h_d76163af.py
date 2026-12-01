import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (40, 150, "int"),        # ventana larga para media/desviación del spread
    "vol_mult": (0.6, 1.6, "float"),  # umbral del filtro de régimen: vol corta < vol_mult * vol larga
    "z_in": (1.0, 3.0, "float"),      # z-score de entrada (cruce)
    "z_out": (0.1, 1.2, "float"),     # z-score de salida (reversión consumada)
    "hold_max": (10, 80, "int"),      # barras máximas en posición
}

# Ventana corta fija para medir la volatilidad "reciente" del spread frente a la
# volatilidad "estructural" (z_n). No es un parámetro libre: es la escala de
# calma/ruptura de la relación EUR/AUD vía yen, descrita en la idea.
_VOL_WINDOW_CORTA = 20
# El stop duro se deriva del umbral de entrada (no es un parámetro libre
# independiente), pero sí cambia si z_in cambia, cumpliendo la relación
# "cada parámetro altera entradas o salidas".
_STOP_OFFSET = 2.0


def _spread_z(df_a, df_b, z_n):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=z_n, min_periods=z_n).mean()
    desv_larga = spread.rolling(window=z_n, min_periods=z_n).std(ddof=0)
    desv_corta = spread.rolling(window=_VOL_WINDOW_CORTA, min_periods=_VOL_WINDOW_CORTA).std(ddof=0)

    z = (spread - media) / desv_larga
    return idx, spread, media, desv_larga, desv_corta, z


def indicators(df_a, df_b, z_n, vol_mult, z_in, z_out, hold_max):
    idx, spread, media, desv_larga, desv_corta, z = _spread_z(df_a, df_b, z_n)

    regimen_ok = desv_corta < (vol_mult * desv_larga)
    z_stop = z_in + _STOP_OFFSET

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "desv_larga": desv_larga,
            "desv_corta": desv_corta,
            "z": z,
            "regimen_ok": regimen_ok.astype(float),
            "z_in": z_in,
            "z_out": z_out,
            "z_stop": z_stop,
            "hold_max": hold_max,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_n, vol_mult, z_in, z_out, hold_max):
    idx, spread, media, desv_larga, desv_corta, z = _spread_z(df_a, df_b, z_n)
    regimen_ok = (desv_corta < (vol_mult * desv_larga)).fillna(False)
    z_stop = z_in + _STOP_OFFSET

    n = len(idx)
    z_vals = z.values
    z_prev_vals = z.shift(1).values
    regimen_vals = regimen_ok.values

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(1, n):
        zt = z_vals[i]
        zt_prev = z_prev_vals[i]
        if math.isnan(zt) or math.isnan(zt_prev):
            continue

        if pos == 0:
            cruce_abajo = (zt < -z_in) and (zt_prev >= -z_in)
            cruce_arriba = (zt > z_in) and (zt_prev <= z_in)
            if regimen_vals[i] and cruce_abajo:
                entradas_largo[i] = True
                pos = 1
                barras_en_pos = 0
            elif regimen_vals[i] and cruce_arriba:
                entradas_corto[i] = True
                pos = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            reversion_ok = abs(zt) < z_out
            tiempo_agotado = barras_en_pos >= hold_max
            relacion_rota = abs(zt) > z_stop
            debe_salir = reversion_ok or tiempo_agotado or relacion_rota

            if pos == 1 and debe_salir:
                salidas_largo[i] = True
                pos = 0
                barras_en_pos = 0
            elif pos == -1 and debe_salir:
                salidas_corto[i] = True
                pos = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx).reindex(df_a.index, fill_value=False)
    salidas_largo = pd.Series(salidas_largo, index=idx).reindex(df_a.index, fill_value=False)
    entradas_corto = pd.Series(entradas_corto, index=idx).reindex(df_a.index, fill_value=False)
    salidas_corto = pd.Series(salidas_corto, index=idx).reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto