import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (20, 100, "int"),
    "exit_n": (5, 40, "int"),
    "slow_n": (30, 150, "int"),
    "atr_mult": (1.5, 6.0, "float"),
}


def indicators(df, donchian_n, exit_n, slow_n, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal de entrada: máximo de las N barras ANTERIORES (excluida la actual)
    donchian_high_entry = high.rolling(donchian_n).max().shift(1)

    # Canal de salida: mínimo de las exit_n barras ANTERIORES (excluida la actual)
    donchian_low_exit = low.rolling(exit_n).min().shift(1)

    # Media lenta y su pendiente (comparada con su valor slow_n/2 barras atrás)
    slow_ma = close.rolling(slow_n).mean()
    half = max(1, slow_n // 2)
    slow_ma_prev = slow_ma.shift(half)
    slow_ma_slope = slow_ma - slow_ma_prev

    # ATR(14) clásico
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["slow_ma"] = slow_ma
    out["slow_ma_slope"] = slow_ma_slope
    out["atr14"] = atr14
    out["atr_mult"] = atr_mult
    return out


def generate_signals(df, donchian_n, exit_n, slow_n, atr_mult):
    close = df["close"]
    ind = indicators(df, donchian_n, exit_n, slow_n, atr_mult)

    donchian_high_entry = ind["donchian_high_entry"]
    donchian_low_exit = ind["donchian_low_exit"]
    slow_ma_slope = ind["slow_ma_slope"]
    atr14 = ind["atr14"]

    breakout = close > donchian_high_entry
    slope_ok = slow_ma_slope > 0

    entries = (breakout & slope_ok).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    close_vals = close.values
    donchian_low_exit_vals = donchian_low_exit.values
    atr_vals = atr14.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            c = close_vals[i]
            dl = donchian_low_exit_vals[i]
            stop_level = entry_price - atr_mult * entry_atr if not np.isnan(entry_atr) else np.nan

            donchian_exit_hit = (not np.isnan(dl)) and (c < dl)
            stop_hit = (not np.isnan(stop_level)) and (c < stop_level)

            if donchian_exit_hit or stop_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
        else:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]

    return entries, exits