import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback_bars": (5, 40, "int"),
    "vol_window": (20, 120, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.2, 1.5, "float"),
    "hold_max": (6, 60, "int"),
}


def _ret_n(close, n):
    return close / close.shift(n) - 1.0


def indicators(df_a, df_b, lookback_bars, vol_window, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_ag = _ret_n(close_a, lookback_bars)
    ret_au = _ret_n(close_b, lookback_bars)

    dif = ret_ag - ret_au
    dif_std = dif.rolling(vol_window).std()
    dif_escalado = dif / dif_std.replace(0.0, np.nan)

    min3_a = close_a.rolling(3).min()
    min3_b = close_b.rolling(3).min()
    detuvo_a = close_a > min3_a
    detuvo_b = close_b > min3_b

    out = pd.DataFrame(index=df_a.index)
    out["ret_ag"] = ret_ag
    out["ret_au"] = ret_au
    out["dif"] = dif
    out["dif_std"] = dif_std
    out["dif_escalado"] = dif_escalado
    out["detuvo_a"] = detuvo_a
    out["detuvo_b"] = detuvo_b
    return out


def generate_signals(df_a, df_b, lookback_bars, vol_window, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, lookback_bars, vol_window, umbral_entrada, umbral_salida, hold_max)

    dif_escalado = ind["dif_escalado"]
    detuvo = ind["detuvo_a"] & ind["detuvo_b"]
    valido = dif_escalado.notna()

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    dif_vals = dif_escalado.values
    detuvo_vals = detuvo.values
    valido_vals = valido.values

    en_largo = False
    barras_en_largo = 0

    for i in range(n):
        if not valido_vals[i]:
            if en_largo:
                barras_en_largo += 1
            continue

        d = dif_vals[i]

        if en_largo:
            barras_en_largo += 1
            salir = (d >= -umbral_salida) or (barras_en_largo >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_largo = 0
        else:
            entrar = (d < -umbral_entrada) and detuvo_vals[i]
            if entrar:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_largo = 0

    # Estrategia direccional: solo un lado del spread (largo spread = comprar
    # plata barata relativa). No se emiten señales de corto para no
    # introducir una asimetría no justificada por el razonamiento de la idea.
    return entradas_largo, salidas_largo, entradas_corto, salidas_corto