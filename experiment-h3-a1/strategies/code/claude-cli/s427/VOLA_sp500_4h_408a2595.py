import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_len": (10, 60, "int"),
    "vol_pct": (0.4, 0.7, "float"),
    "exit_buffer": (0.1, 0.3, "float"),
    "trend_len": (50, 200, "int"),
}


def indicators(df, vol_len, vol_pct, exit_buffer, trend_len):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(window=vol_len, min_periods=vol_len).std()

    roll_window = 500
    min_hist = max(vol_len * 2, 60)

    vol_rank = realized_vol.rolling(window=roll_window, min_periods=min_hist).apply(
        lambda x: (x.iloc[-1] > x).mean() if x.notna().all() else np.nan,
        raw=False,
    )

    trend_ma = close.rolling(window=trend_len, min_periods=trend_len).mean()

    entry_threshold = pd.Series(vol_pct, index=df.index)
    exit_threshold = pd.Series(min(vol_pct + exit_buffer, 1.0), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["trend_ma"] = trend_ma
    out["entry_threshold"] = entry_threshold
    out["exit_threshold"] = exit_threshold

    return out


def generate_signals(df, vol_len, vol_pct, exit_buffer, trend_len):
    ind = indicators(df, vol_len, vol_pct, exit_buffer, trend_len)
    close = df["close"]

    vol_rank = ind["vol_rank"]
    trend_ma = ind["trend_ma"]
    exit_thr = min(vol_pct + exit_buffer, 1.0)

    valid = vol_rank.notna() & trend_ma.notna()

    entries = (vol_rank < vol_pct) & (close > trend_ma) & valid
    exits = ((vol_rank > exit_thr) | (close < trend_ma)) & valid

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits