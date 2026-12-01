import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "pct_comp": (5.0, 40.0, "float"),
    "donchian_n": (5, 40, "int"),
    "k_vol": (0.8, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, pct_comp, donchian_n, k_vol, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Percentil de compresión: percentil de atr actual dentro de las últimas
    # 200 observaciones (solo pasado, sin usar el valor futuro)
    def rolling_pct_rank(s, window):
        def pct_rank(x):
            last = x[-1]
            return (x <= last).sum() / len(x) * 100.0

        return s.rolling(window, min_periods=window).apply(pct_rank, raw=True)

    atr_pctrank = rolling_pct_rank(atr, 200)

    donchian_high_prev = high.rolling(donchian_n, min_periods=donchian_n).max().shift(1)
    donchian_low_prev = low.rolling(donchian_n, min_periods=donchian_n).min().shift(1)

    vol_avg = volume.rolling(atr_n, min_periods=atr_n).mean()
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pctrank": atr_pctrank,
            "donchian_high_prev": donchian_high_prev,
            "donchian_low_prev": donchian_low_prev,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, pct_comp, donchian_n, k_vol, hold_max):
    ind = indicators(df, atr_n, pct_comp, donchian_n, k_vol, hold_max)
    close = df["close"]

    compression = ind["atr_pctrank"] <= pct_comp
    breakout_up = close > ind["donchian_high_prev"]
    vol_confirm = ind["vol_ratio"] > k_vol

    entries_raw = compression & breakout_up & vol_confirm
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    donchian_low = ind["donchian_low_prev"]

    close_vals = close.values
    low_exit_vals = donchian_low.values
    entry_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            exit_signal = False
            if not np.isnan(low_exit_vals[i]) and close_vals[i] < low_exit_vals[i]:
                exit_signal = True
            if bars_held >= hold_max:
                exit_signal = True
            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits