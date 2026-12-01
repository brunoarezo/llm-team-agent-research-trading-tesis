import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (14, 20, "int"),
    "atr_n": (5, 30, "int"),
    "k_calma": (0.6, 1.4, "float"),
    "hold_bars": (12, 48, "int"),
    "k_stop": (1.0, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_entrada, atr_n, k_calma, hold_bars, k_stop):
    tr = _true_range(df)
    atr_corto = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_largo = tr.rolling(window=5 * atr_n, min_periods=5 * atr_n).mean()

    atr_corto_prev = atr_corto.shift(1)
    atr_largo_prev = atr_largo.shift(1)

    umbral_calma = k_calma * atr_largo_prev
    rango_contenido = atr_corto_prev < umbral_calma

    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_corto_prev"] = atr_corto_prev
    out["atr_largo_prev"] = atr_largo_prev
    out["umbral_calma"] = umbral_calma
    out["rango_contenido"] = rango_contenido.astype(float)
    out["es_hora_entrada"] = es_hora_entrada.astype(float)
    return out


def generate_signals(df, hora_entrada, atr_n, k_calma, hold_bars, k_stop):
    ind = indicators(df, hora_entrada, atr_n, k_calma, hold_bars, k_stop)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    rango_ok = ind["rango_contenido"].fillna(0).astype(bool)
    hora_ok = ind["es_hora_entrada"].fillna(0).astype(bool)
    atr_entrada_ref = ind["atr_corto_prev"]

    señal_entrada_bruta = (rango_ok & hora_ok).to_numpy()

    close = df["close"].to_numpy()
    atr_ref_arr = atr_entrada_ref.to_numpy()

    en_posicion = False
    barra_entrada = -1
    close_entrada = np.nan
    atr_en_entrada = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if señal_entrada_bruta[i] and not np.isnan(atr_ref_arr[i]) and atr_ref_arr[i] > 0:
                entries_arr[i] = True
                en_posicion = True
                barra_entrada = i
                close_entrada = close[i]
                atr_en_entrada = atr_ref_arr[i]
        else:
            barras_transcurridas = i - barra_entrada
            retorno_acumulado = close[i] - close_entrada
            stop_saltado = False
            if atr_en_entrada > 0:
                stop_saltado = retorno_acumulado < -k_stop * atr_en_entrada

            tiempo_cumplido = barras_transcurridas >= hold_bars

            if tiempo_cumplido or stop_saltado:
                exits_arr[i] = True
                en_posicion = False
                barra_entrada = -1
                close_entrada = np.nan
                atr_en_entrada = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits