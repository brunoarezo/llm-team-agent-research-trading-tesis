import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_calma": (0.1, 1.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _compute_z(df_a, df_b, lookback):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=lookback, min_periods=lookback).mean()
    desvio = spread.rolling(window=lookback, min_periods=lookback).std()
    z = (spread - media) / desvio.replace(0.0, np.nan)
    return spread, media, desvio, z


def indicators(df_a, df_b, lookback, z_entrada, z_calma, z_salida, hold_max):
    spread, media, desvio, z = _compute_z(df_a, df_b, lookback)

    fecha = df_a.index.normalize()
    dia_cambia = pd.Series(fecha, index=df_a.index).ne(
        pd.Series(fecha, index=df_a.index).shift(1)
    )
    # z de la ultima barra de la sesion anterior, disponible al abrir la sesion actual
    z_prev_cierre = z.shift(1).where(dia_cambia).ffill()

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["z_prev_cierre_sesion"] = z_prev_cierre
    return out


def generate_signals(df_a, df_b, lookback, z_entrada, z_calma, z_salida, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entrada, z_calma, z_salida, hold_max)
    z = ind["z"]
    z_prev = ind["z_prev_cierre_sesion"]

    n = len(z)
    idx = z.index

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    z_prev_vals = z_prev.to_numpy()

    valido = ~np.isnan(z_vals) & ~np.isnan(z_prev_vals)

    cond_largo_raw = valido & (z_vals < -z_entrada) & (np.abs(z_prev_vals) <= z_calma)
    cond_corto_raw = valido & (z_vals > z_entrada) & (np.abs(z_prev_vals) <= z_calma)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if posicion == 0:
            if cond_largo_raw[i]:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_corto_raw[i]:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            zi = z_vals[i]
            salir = (not np.isnan(zi) and abs(zi) < z_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            zi = z_vals[i]
            salir = (not np.isnan(zi) and abs(zi) < z_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto