import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (15, 220, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.0, 0.8, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df_a, df_b, z_win, z_entrada, z_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ratio = close_a / close_b

    media = ratio.rolling(window=z_win, min_periods=z_win).mean()
    desvio = ratio.rolling(window=z_win, min_periods=z_win).std(ddof=0)

    z = (ratio - media) / desvio.replace(0.0, np.nan)

    # Actividad relativa de cada pata: volumen de la barra previa cerrada
    # frente a su mediana sobre la misma ventana de régimen.
    vol_a_prev = df_a["volume"].shift(1)
    vol_b_prev = df_b["volume"].shift(1)

    med_vol_a = df_a["volume"].shift(1).rolling(window=z_win, min_periods=z_win).median()
    med_vol_b = df_b["volume"].shift(1).rolling(window=z_win, min_periods=z_win).median()

    actividad_a = vol_a_prev > med_vol_a
    actividad_b = vol_b_prev > med_vol_b
    flujo_asimetrico = (actividad_a | actividad_b)

    out = pd.DataFrame(index=ratio.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["vol_a_prev"] = vol_a_prev
    out["vol_b_prev"] = vol_b_prev
    out["med_vol_a"] = med_vol_a
    out["med_vol_b"] = med_vol_b
    out["flujo_asimetrico"] = flujo_asimetrico
    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entrada, z_salida, hold_max)
    z = ind["z"]
    flujo = ind["flujo_asimetrico"]

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    flujo_vals = flujo.to_numpy()

    estado = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    entradas_largo_np = np.zeros(n, dtype=bool)
    salidas_largo_np = np.zeros(n, dtype=bool)
    entradas_corto_np = np.zeros(n, dtype=bool)
    salidas_corto_np = np.zeros(n, dtype=bool)

    for i in range(n):
        zv = z_vals[i]
        fv = flujo_vals[i]

        if np.isnan(zv):
            continue

        if estado == 0:
            if zv < -z_entrada and fv:
                entradas_largo_np[i] = True
                estado = 1
                barras_en_pos = 0
            elif zv > z_entrada and fv:
                entradas_corto_np[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            if abs(zv) < z_salida or barras_en_pos >= hold_max:
                salidas_largo_np[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zv) < z_salida or barras_en_pos >= hold_max:
                salidas_corto_np[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_np, index=idx)
    salidas_largo = pd.Series(salidas_largo_np, index=idx)
    entradas_corto = pd.Series(entradas_corto_np, index=idx)
    salidas_corto = pd.Series(salidas_corto_np, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto