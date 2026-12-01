import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (60, 200, "int"),
    "ma_corta": (10, 40, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr": (0.3, 2.0, "float"),
    "hold_max": (8, 40, "int"),
}


def indicators(df, ma_larga, ma_corta, atr_n, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_larga_serie = close.rolling(ma_larga).mean()
    ma_corta_serie = close.rolling(ma_corta).mean()

    ma_larga_prev = ma_larga_serie.shift(ma_larga)
    slope_pos = ma_larga_serie > ma_larga_prev

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    trend_intact = (close > ma_larga_serie) & slope_pos

    retroceso_nivel = ma_corta_serie - k_atr * atr
    objetivo_salida = ma_corta_serie + 0.5 * k_atr * atr

    tocó_retroceso = (low <= retroceso_nivel) & (close < ma_corta_serie)

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga_serie
    out["ma_corta"] = ma_corta_serie
    out["ma_larga_prev"] = ma_larga_prev
    out["atr"] = atr
    out["trend_intact"] = trend_intact
    out["retroceso_nivel"] = retroceso_nivel
    out["objetivo_salida"] = objetivo_salida
    out["tocó_retroceso"] = tocó_retroceso
    return out


def generate_signals(df, ma_larga, ma_corta, atr_n, k_atr, hold_max):
    ind = indicators(df, ma_larga, ma_corta, atr_n, k_atr, hold_max)
    close = df["close"]

    entries_raw = ind["trend_intact"] & ind["tocó_retroceso"]
    entries_raw = entries_raw.fillna(False)

    exit_target = close > ind["objetivo_salida"]
    exit_invalid = close < ind["ma_larga"]
    exit_signal_raw = (exit_target | exit_invalid).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries_raw.to_numpy()
    exit_arr = exit_signal_raw.to_numpy()
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries_out[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if exit_arr[i] or bars_in_trade >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits