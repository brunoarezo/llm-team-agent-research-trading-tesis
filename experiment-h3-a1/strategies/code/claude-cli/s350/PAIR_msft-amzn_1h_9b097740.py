import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _session_bar_index(idx):
    """Posición de cada barra dentro de su sesión (0 = primera barra del día)."""
    dates = pd.Series(idx.date, index=idx)
    pos = dates.groupby(dates).cumcount()
    return pos


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    d = spread.diff()

    media = spread.rolling(ventana).mean()
    vol_cambio = d.rolling(ventana).std() * math.sqrt(ventana) / 2.0

    z = (spread - media) / vol_cambio
    # Usar solo información hasta la barra anterior: desplazar el z-score una barra
    z_prev = z.shift(1)

    bar_pos = _session_bar_index(idx)
    es_primera_barra_sesion = bar_pos == 0

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["d"] = d
    out["media"] = media
    out["vol_cambio"] = vol_cambio
    out["z"] = z
    out["z_prev"] = z_prev
    out["es_primera_barra_sesion"] = es_primera_barra_sesion

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max)

    z = ind["z_prev"]
    barra_valida = ~ind["es_primera_barra_sesion"]
    z_valido = z.notna()

    cond_valida = barra_valida & z_valido

    entradas_largo = cond_valida & (z <= -umbral_entrada)
    entradas_corto = cond_valida & (z >= umbral_entrada)

    # Salidas por reversión cumplida o por ruptura del residuo
    salida_por_reversion = z_valido & (z.abs() <= umbral_salida)
    salida_por_stop = z_valido & (z.abs() >= umbral_stop)

    salidas_largo = salida_por_reversion | salida_por_stop
    salidas_corto = salida_por_reversion | salida_por_stop

    # hold_max: contar barras desde la entrada para forzar salida por tiempo
    idx = z.index
    n = len(idx)
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_arr = salidas_largo.to_numpy().copy()
    salidas_corto_arr = salidas_corto.to_numpy().copy()

    # Simular posición para aplicar hold_max y asegurar exclusividad
    pos = 0  # 0: plano, 1: largo spread, -1: corto spread
    barras_en_pos = 0
    out_entradas_largo = np.zeros(n, dtype=bool)
    out_entradas_corto = np.zeros(n, dtype=bool)
    out_salidas_largo = np.zeros(n, dtype=bool)
    out_salidas_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        if pos == 0:
            if entradas_largo_arr[i]:
                pos = 1
                barras_en_pos = 0
                out_entradas_largo[i] = True
            elif entradas_corto_arr[i]:
                pos = -1
                barras_en_pos = 0
                out_entradas_corto[i] = True
        elif pos == 1:
            barras_en_pos += 1
            if salidas_largo_arr[i] or barras_en_pos >= hold_max:
                out_salidas_largo[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            if salidas_corto_arr[i] or barras_en_pos >= hold_max:
                out_salidas_corto[i] = True
                pos = 0
                barras_en_pos = 0

    entradas_largo_final = pd.Series(out_entradas_largo, index=idx)
    entradas_corto_final = pd.Series(out_entradas_corto, index=idx)
    salidas_largo_final = pd.Series(out_salidas_largo, index=idx)
    salidas_corto_final = pd.Series(out_salidas_corto, index=idx)

    return entradas_largo_final, salidas_largo_final, entradas_corto_final, salidas_corto_final