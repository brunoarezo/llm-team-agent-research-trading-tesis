import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ini": (0, 6, "int"),
    "range_n": (3, 15, "int"),
    "factor_contraccion": (0.4, 0.95, "float"),
    "ma_n": (20, 150, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, hora_ini, range_n, factor_contraccion, ma_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hora = df.index.hour
    ventana_asia = (hora >= hora_ini) & (hora < (hora_ini + 6) % 24) if hora_ini + 6 <= 24 else (
        (hora >= hora_ini) | (hora < (hora_ini + 6) - 24)
    )

    rango = (high - low)
    rango_medio = rango.rolling(range_n, min_periods=range_n).mean()
    mediana_larga = rango.rolling(100, min_periods=100).median()
    umbral_contraccion = mediana_larga.shift(1) * factor_contraccion
    rango_medio_prev = rango_medio.shift(1)

    sma = close.rolling(ma_n, min_periods=ma_n).mean()
    sma_prev = sma.shift(1)
    close_prev = close.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ventana_asia"] = ventana_asia
    out["rango_medio_prev"] = rango_medio_prev
    out["umbral_contraccion"] = umbral_contraccion
    out["sma_prev"] = sma_prev
    out["close_prev"] = close_prev
    out["contraccion_activa"] = rango_medio_prev < umbral_contraccion
    out["por_encima_sma"] = close_prev > sma_prev
    return out


def generate_signals(df, hora_ini, range_n, factor_contraccion, ma_n, hold_bars):
    ind = indicators(df, hora_ini, range_n, factor_contraccion, ma_n, hold_bars)

    entries_raw = (
        ind["ventana_asia"]
        & ind["contraccion_activa"]
        & ind["por_encima_sma"]
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    sma_prev = ind["sma_prev"]

    in_position = False
    bars_in_trade = 0

    entries_arr = entries_raw.values
    close_arr = close.values
    sma_prev_arr = sma_prev.values

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            sma_val = sma_prev_arr[i]
            break_sma = (not math.isnan(sma_val)) and (close_arr[i] < sma_val)
            time_exit = bars_in_trade >= hold_bars
            if break_sma or time_exit:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits