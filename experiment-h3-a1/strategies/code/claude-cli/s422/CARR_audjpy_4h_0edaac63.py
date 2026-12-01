import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 40, "int"),
    "vol_pct": (20, 50, "int"),
    "ma_len": (50, 200, "int"),
    "hold_max": (12, 48, "int"),
}


def indicators(df, vol_lookback, vol_pct, ma_len, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    real_vol = log_ret.rolling(window=vol_lookback).std()

    long_window = 500
    vol_rank = real_vol.rolling(window=long_window).apply(
        lambda x: (x.rank(pct=True).iloc[-1]) if x.notna().sum() > 0 else np.nan,
        raw=False,
    )

    entry_threshold = vol_pct / 100.0
    exit_threshold = 0.70

    ma = close.rolling(window=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["real_vol"] = real_vol
    out["vol_rank"] = vol_rank
    out["entry_threshold"] = entry_threshold
    out["exit_threshold"] = exit_threshold
    out["ma"] = ma
    out["close_above_ma"] = close > ma

    return out


def generate_signals(df, vol_lookback, vol_pct, ma_len, hold_max):
    ind = indicators(df, vol_lookback, vol_pct, ma_len, hold_max)

    vol_rank = ind["vol_rank"]
    entry_threshold = vol_pct / 100.0
    exit_threshold = 0.70
    close_above_ma = ind["close_above_ma"]
    close_below_ma = ~close_above_ma

    low_vol_regime = vol_rank < entry_threshold
    high_vol_regime = vol_rank > exit_threshold

    raw_entry = low_vol_regime & close_above_ma
    raw_exit_signal = high_vol_regime | close_below_ma

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    raw_entry_vals = raw_entry.values
    raw_exit_vals = raw_exit_signal.values

    for i in range(n):
        if not in_position:
            if bool(raw_entry_vals[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            exit_now = bool(raw_exit_vals[i]) or (bars_in_position >= hold_max)
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits