import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (100, 400, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "max_bars": (15, 80, "int"),
}


def _london_session_mask(index):
    horas = index.hour
    return (horas >= 7) & (horas < 16)


def indicators(df_a, df_b, ventana, z_in, z_stop, max_bars):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv.replace(0.0, np.nan)

    en_londres = _london_session_mask(idx)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z_score"] = z
    out["en_londres"] = en_londres
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_stop, max_bars):
    ind = indicators(df_a, df_b, ventana, z_in, z_stop, max_bars)
    idx = ind.index

    z = ind["z_score"]
    en_londres = ind["en_londres"]

    z_prev = z.shift(1)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valido = z.notna() & z_prev.notna()

    # Entradas: solo en sesión de Londres, spread desviado más allá del umbral
    entradas_largo = z_valido & en_londres & (z < -z_in)
    entradas_corto = z_valido & en_londres & (z > z_in)

    # Salidas por cruce de cero (evaluable en cualquier hora, no solo en Londres)
    cruce_al_alza = z_valido & (z_prev < 0) & (z >= 0)
    cruce_a_la_baja = z_valido & (z_prev > 0) & (z <= 0)

    # Salidas por stop: separación extrema (cambio de régimen real)
    stop_largo = z_valido & (z < -z_stop)
    stop_corto = z_valido & (z > z_stop)

    # Salida por tiempo: se calcula recorriendo el estado de posición,
    # ya que max_bars depende de cuánto tiempo lleva abierta la posición.
    n = len(idx)
    en_largo = False
    en_corto = False
    barras_en_pos = 0

    arr_entradas_largo = entradas_largo.to_numpy()
    arr_entradas_corto = entradas_corto.to_numpy()
    arr_cruce_alza = cruce_al_alza.to_numpy()
    arr_cruce_baja = cruce_a_la_baja.to_numpy()
    arr_stop_largo = stop_largo.to_numpy()
    arr_stop_corto = stop_corto.to_numpy()

    out_entradas_largo = np.zeros(n, dtype=bool)
    out_salidas_largo = np.zeros(n, dtype=bool)
    out_entradas_corto = np.zeros(n, dtype=bool)
    out_salidas_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        salida_forzada = False

        if en_largo:
            barras_en_pos += 1
            if arr_cruce_alza[i] or arr_stop_largo[i] or barras_en_pos >= max_bars:
                out_salidas_largo[i] = True
                en_largo = False
                barras_en_pos = 0
                salida_forzada = True
        elif en_corto:
            barras_en_pos += 1
            if arr_cruce_baja[i] or arr_stop_corto[i] or barras_en_pos >= max_bars:
                out_salidas_corto[i] = True
                en_corto = False
                barras_en_pos = 0
                salida_forzada = True

        if not en_largo and not en_corto:
            # Solo se abre nueva posición si no se acaba de cerrar en esta misma barra
            # una posición del mismo tipo (evita reabrir instantáneo con datos ya vistos),
            # y nunca se abren largo y corto a la vez (son excluyentes por construcción:
            # arr_entradas_largo y arr_entradas_corto no pueden ser True simultáneamente
            # porque dependen de z < -z_in y z > z_in respectivamente).
            if arr_entradas_largo[i] and not salida_forzada:
                out_entradas_largo[i] = True
                en_largo = True
                barras_en_pos = 0
            elif arr_entradas_corto[i] and not salida_forzada:
                out_entradas_corto[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(out_entradas_largo, index=idx)
    salidas_largo = pd.Series(out_salidas_largo, index=idx)
    entradas_corto = pd.Series(out_entradas_corto, index=idx)
    salidas_corto = pd.Series(out_salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto