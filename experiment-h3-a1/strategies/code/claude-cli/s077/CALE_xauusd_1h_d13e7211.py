import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (10, 20, "int"),
    "ventana_tendencia": (20, 120, "int"),
    "hold_horas": (4, 24, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "atr_ventana": (10, 40, "int"),
}


def indicators(df, hora_entrada, ventana_tendencia, hold_horas, stop_atr, atr_ventana):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(window=ventana_tendencia, min_periods=ventana_tendencia).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_ventana, min_periods=atr_ventana).mean()

    dow = df.index.dayofweek
    hour = df.index.hour

    es_jueves_hora = pd.Series((dow == 3) & (hour == hora_entrada), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["atr"] = atr
    out["es_jueves_hora"] = es_jueves_hora
    out["fortaleza"] = close - sma_tendencia

    return out


def generate_signals(df, hora_entrada, ventana_tendencia, hold_horas, stop_atr, atr_ventana):
    close = df["close"]
    ind = indicators(df, hora_entrada, ventana_tendencia, hold_horas, stop_atr, atr_ventana)

    sma_tendencia = ind["sma_tendencia"]
    atr = ind["atr"]
    es_jueves_hora = ind["es_jueves_hora"]

    condicion_entrada = es_jueves_hora & (close > sma_tendencia) & sma_tendencia.notna() & atr.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(condicion_entrada.values)[0]

    close_vals = close.values

    for idx in entry_idx:
        # evita apilar entradas si ya hay una posicion abierta desde una senal previa
        entries.iloc[idx] = True

        entry_price = close_vals[idx]
        entry_atr = atr.values[idx]
        stop_level = entry_price - stop_atr * entry_atr

        limite_temporal = min(idx + hold_horas, n - 1)

        salida_idx = limite_temporal
        for j in range(idx + 1, limite_temporal + 1):
            if close_vals[j] < stop_level:
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    return entries, exits