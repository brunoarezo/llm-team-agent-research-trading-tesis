import pandas as pd
import numpy as np

PARAM_SPACE = {
    "canal_n": (25, 80, "int"),
    "salida_n": (8, 40, "int"),
    "tendencia_n": (20, 120, "int"),
    "stop_atr": (1.5, 6.0, "float"),
}


def indicators(df, canal_n, salida_n, tendencia_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_alto = high.shift(1).rolling(canal_n).max()
    canal_bajo_salida = low.shift(1).rolling(salida_n).min()
    media_tendencia = close.rolling(tendencia_n).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["canal_bajo_salida"] = canal_bajo_salida
    out["media_tendencia"] = media_tendencia
    out["atr"] = atr
    return out


def generate_signals(df, canal_n, salida_n, tendencia_n, stop_atr):
    close = df["close"]

    ind = indicators(df, canal_n, salida_n, tendencia_n, stop_atr)
    canal_alto = ind["canal_alto"]
    canal_bajo_salida = ind["canal_bajo_salida"]
    media_tendencia = ind["media_tendencia"]
    atr = ind["atr"]

    entradas_raw = (close > canal_alto) & (close > media_tendencia)
    salida_canal_raw = close < canal_bajo_salida

    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    max_desde_entrada = np.nan

    entradas_raw_vals = entradas_raw.values
    salida_canal_vals = salida_canal_raw.values
    close_vals = close.values
    atr_vals = atr.values
    valid = ~(canal_alto.isna() | media_tendencia.isna() | canal_bajo_salida.isna() | atr.isna()).values

    for i in range(len(df)):
        if not en_posicion:
            if valid[i] and entradas_raw_vals[i]:
                entradas.iloc[i] = True
                en_posicion = True
                max_desde_entrada = close_vals[i]
        else:
            if close_vals[i] > max_desde_entrada:
                max_desde_entrada = close_vals[i]

            stop_nivel = max_desde_entrada - stop_atr * atr_vals[i] if not np.isnan(atr_vals[i]) else -np.inf
            salir = salida_canal_vals[i] or (close_vals[i] < stop_nivel)

            if salir:
                salidas.iloc[i] = True
                en_posicion = False
                max_desde_entrada = np.nan

    return entradas, salidas