import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # ventana de la media/desv movil del residuo (ancla_n)
    "z_entrada": (1.0, 3.0, "float"),   # umbral de dislocacion para abrir el spread
    "z_salida": (0.1, 1.5, "float"),    # umbral de |z| para cerrar por convergencia
    "z_stop": (2.5, 6.0, "float"),      # umbral de |z| para cerrar por invalidacion (> z_entrada)
    "act_mult": (1.0, 3.0, "float"),    # exigencia de expansion de actividad (flujo forzado)
}

# ventana fija (no libre) para la media de referencia de la actividad, tal
# como especifica la idea original ("media_movil(volume,100)")
_ACT_WINDOW = 100
# cota dura de barras en posicion (salvaguarda de riesgo, no forma parte de
# la logica de reversion/invalidacion que ya cubren z_salida y z_stop)
_HOLD_MAX = 240


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, act_mult):
    idx = df_a.index.intersection(df_b.index)

    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)
    vol_a = df_a["volume"].reindex(idx)
    vol_b = df_b["volume"].reindex(idx)

    # Residuo en dolares por barril (no logaritmico): la banda de arbitraje
    # es un coste de transporte en dolares, no un porcentaje.
    r = close_a - close_b

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv

    # Firma de flujo forzado: expansion de actividad en al menos una de las
    # dos patas frente a su propia media reciente.
    act_a = vol_a / vol_a.rolling(window=_ACT_WINDOW, min_periods=_ACT_WINDOW).mean()
    act_b = vol_b / vol_b.rolling(window=_ACT_WINDOW, min_periods=_ACT_WINDOW).mean()
    act_max = pd.concat([act_a, act_b], axis=1).max(axis=1)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["act_a"] = act_a
    out["act_b"] = act_b
    out["act_max"] = act_max
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop, act_mult):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_stop, act_mult)
    idx = ind.index

    z = ind["z"].to_numpy()
    act_max = ind["act_max"].to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        ai = act_max[i]
        if math.isnan(zi) or math.isnan(ai):
            continue

        if position == 0:
            if zi < -z_entrada and ai > act_mult:
                entradas_largo[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > z_entrada and ai > act_mult:
                entradas_corto[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(zi) < z_salida or abs(zi) > z_stop or bars_in_pos >= _HOLD_MAX:
                salidas_largo[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) < z_salida or abs(zi) > z_stop or bars_in_pos >= _HOLD_MAX:
                salidas_corto[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx).reindex(df_a.index, fill_value=False)
    salidas_largo = pd.Series(salidas_largo, index=idx).reindex(df_a.index, fill_value=False)
    entradas_corto = pd.Series(entradas_corto, index=idx).reindex(df_a.index, fill_value=False)
    salidas_corto = pd.Series(salidas_corto, index=idx).reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto