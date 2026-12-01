import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "vol_bars": (2, 24, "int"),
    "min_move": (0.1, 2.0, "float"),
    "hold_max": (4, 96, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, vol_bars, min_move, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = log_a + log_b

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (s - media) / desv

    s_prev_vol = s.shift(vol_bars)
    dislocacion = (s - s_prev_vol).abs()
    dislocacion_umbral = min_move * desv
    movimiento_valido = dislocacion > dislocacion_umbral

    out = pd.DataFrame(index=s.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["s"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["dislocacion"] = dislocacion
    out["dislocacion_umbral"] = dislocacion_umbral
    out["movimiento_valido"] = movimiento_valido

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, vol_bars, min_move, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, vol_bars, min_move, hold_max)

    z = ind["z"]
    movimiento_valido = ind["movimiento_valido"]

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    mov_vals = movimiento_valido.to_numpy()

    valido = ~np.isnan(z_vals)

    # condiciones crudas de entrada (antes de exclusividad y de estado)
    cond_largo_raw = valido & mov_vals & (z_vals < -umbral_z)
    cond_corto_raw = valido & mov_vals & (z_vals > umbral_z)

    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        zi_valido = valido[i]

        if posicion == 1:
            barras_en_pos += 1
            cruza_cero = zi_valido and zi >= 0.0
            expira = barras_en_pos >= hold_max
            if cruza_cero or expira:
                salidas_largo_arr[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            cruza_cero = zi_valido and zi <= 0.0
            expira = barras_en_pos >= hold_max
            if cruza_cero or expira:
                salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if cond_largo_raw[i] and not cond_corto_raw[i]:
                entradas_largo_arr[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_corto_raw[i] and not cond_largo_raw[i]:
                entradas_corto_arr[i] = True
                posicion = -1
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto