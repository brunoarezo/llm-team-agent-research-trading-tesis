import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "mult_tr": (1.0, 3.0, "float"),
    "trend_len": (20, 100, "int"),
    "hold_max": (3, 20, "int"),
    "stop_mult": (0.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_len, mult_tr, trend_len, hold_max, stop_mult):
    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    range_bar = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / range_bar.replace(0, np.nan)
    trend_ma = df["close"].rolling(trend_len, min_periods=trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["range_bar"] = range_bar
    out["close_pos_in_range"] = close_pos
    out["trend_ma"] = trend_ma
    out["range_expansion_ratio"] = range_bar / atr.replace(0, np.nan)
    return out


def generate_signals(df, atr_len, mult_tr, trend_len, hold_max, stop_mult):
    ind = indicators(df, atr_len, mult_tr, trend_len, hold_max, stop_mult)

    tr = ind["true_range"]
    atr = ind["atr"]
    range_bar = ind["range_bar"]
    close_pos = ind["close_pos_in_range"]
    trend_ma = ind["trend_ma"]

    signal_bar = (
        (tr > mult_tr * atr)
        & (close_pos < 0.33)
        & (df["close"] > trend_ma)
    )
    signal_bar = signal_bar.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr_vals = atr.values
    signal_vals = signal_bar.values

    in_position = False
    entry_idx = -1
    sig_high = np.nan
    sig_low = np.nan
    sig_atr = np.nan

    for i in range(n):
        if not in_position:
            if signal_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                sig_high = high[i]
                sig_low = low[i]
                sig_atr = atr_vals[i]
        else:
            bars_held = i - entry_idx
            stop_level = sig_low - stop_mult * sig_atr
            exit_cond = (
                (close[i] > sig_high)
                or (bars_held >= hold_max)
                or (close[i] < stop_level)
            )
            if exit_cond:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits