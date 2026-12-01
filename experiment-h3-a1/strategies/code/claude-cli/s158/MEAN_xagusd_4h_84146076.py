import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 100, "int"),        # periodo de la media de tendencia
    "slope_n": (3, 20, "int"),       # barras para medir pendiente de la media
    "pull_atr": (0.3, 2.5, "float"), # profundidad minima del retroceso en ATR
    "hi_n": (5, 40, "int"),          # ventana de maximos/minimos recientes
    "hold_max": (5, 60, "int"),      # barras maximas en posicion
}


def _atr14(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14, min_periods=14).mean()


def indicators(df, ma_n, slope_n, pull_atr, hi_n, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    ma_shift1 = ma.shift(1)
    ma_slope = ma_shift1 - ma_shift1.shift(slope_n)

    atr14 = _atr14(df)

    roll_high = high.rolling(hi_n, min_periods=hi_n).max().shift(1)
    roll_low = low.rolling(hi_n, min_periods=hi_n).min().shift(1)

    pullback_atr = (roll_high - close) / atr14

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ma_shift1"] = ma_shift1
    out["ma_slope"] = ma_slope
    out["atr14"] = atr14
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["pullback_atr"] = pullback_atr
    return out


def generate_signals(df, ma_n, slope_n, pull_atr, hi_n, hold_max):
    close = df["close"]
    ind = indicators(df, ma_n, slope_n, pull_atr, hi_n, hold_max)

    trend_price_cond = close > ind["ma_shift1"]
    slope_cond = ind["ma_slope"] > 0
    pullback_cond = ind["pullback_atr"] >= pull_atr
    structure_cond = close > ind["roll_low"]

    raw_entry = (trend_price_cond & slope_cond & pullback_cond & structure_cond).fillna(False)

    close_arr = close.to_numpy()
    atr_arr = ind["atr14"].to_numpy()
    roll_high_arr = ind["roll_high"].to_numpy()
    raw_entry_arr = raw_entry.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_roll_high = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                entry_roll_high = roll_high_arr[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            stop_level = entry_price - 2.5 * entry_atr

            exit_resume = (
                not np.isnan(entry_roll_high) and close_arr[i] > entry_roll_high
            )
            exit_time = bars_in_trade >= hold_max
            exit_stop = (
                not np.isnan(stop_level) and close_arr[i] < stop_level
            )

            if exit_resume or exit_time or exit_stop:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_roll_high = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits