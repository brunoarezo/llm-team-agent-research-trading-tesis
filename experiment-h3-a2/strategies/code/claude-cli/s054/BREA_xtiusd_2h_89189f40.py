import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_n": (20, 80, "int"),
    "exit_m": (10, 50, "int"),
    "atr_period": (5, 30, "int"),
    "atr_ma_period": (50, 200, "int"),
    "max_hold": (60, 200, "int"),
}


def indicators(df, entry_n, exit_m, atr_period, atr_ma_period, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    donchian_upper = high.shift(1).rolling(window=entry_n, min_periods=entry_n).max()
    donchian_lower = low.shift(1).rolling(window=exit_m, min_periods=exit_m).min()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = true_range.rolling(window=atr_period, min_periods=atr_period).mean()
    atr_ma = atr.rolling(window=atr_ma_period, min_periods=atr_ma_period).mean()

    entry_signal_raw = (close > donchian_upper) & (atr >= atr_ma)
    entry_signal_raw = entry_signal_raw.fillna(False)

    idx = np.arange(len(df))
    entry_idx = np.where(entry_signal_raw.values, idx, np.nan)
    entry_idx_ffill = pd.Series(entry_idx, index=df.index).ffill()
    bars_since_entry = pd.Series(idx, index=df.index) - entry_idx_ffill

    out = pd.DataFrame(
        {
            "donchian_upper": donchian_upper,
            "donchian_lower": donchian_lower,
            "atr": atr,
            "atr_ma": atr_ma,
            "bars_since_entry": bars_since_entry,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_n, exit_m, atr_period, atr_ma_period, max_hold):
    ind = indicators(df, entry_n, exit_m, atr_period, atr_ma_period, max_hold)
    close = df["close"]

    entries = (close > ind["donchian_upper"]) & (ind["atr"] >= ind["atr_ma"])
    entries = entries.fillna(False)

    channel_exit = close < ind["donchian_lower"]
    time_exit = ind["bars_since_entry"] >= max_hold
    exits = channel_exit.fillna(False) | time_exit.fillna(False)

    return entries, exits