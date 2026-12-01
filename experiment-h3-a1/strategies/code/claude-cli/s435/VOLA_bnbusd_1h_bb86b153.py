import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (8, 60, "int"),
    "vol_pct": (60, 95, "int"),
    "drop_pct": (1.5, 10.0, "float"),
    "hold_bars": (4, 40, "int"),
}


def indicators(df, vol_window, vol_pct, drop_pct, hold_bars):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_window).std()

    vol_rank_pct = realized_vol.rolling(500, min_periods=vol_window).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] * 100.0,
        raw=False,
    )

    vol_prev2 = realized_vol.shift(2)
    vol_decreasing = realized_vol < vol_prev2

    rolling_max_close = close.rolling(vol_window).max()
    drop_from_max_pct = (rolling_max_close - close) / rolling_max_close * 100.0

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_rank_pct"] = vol_rank_pct
    out["vol_decreasing"] = vol_decreasing
    out["rolling_max_close"] = rolling_max_close
    out["drop_from_max_pct"] = drop_from_max_pct
    out["vol_pct_threshold"] = vol_pct
    out["vol_exit_threshold"] = 40.0
    out["drop_pct_threshold"] = drop_pct

    return out


def generate_signals(df, vol_window, vol_pct, drop_pct, hold_bars):
    ind = indicators(df, vol_window, vol_pct, drop_pct, hold_bars)

    high_vol = ind["vol_rank_pct"] >= vol_pct
    vol_decreasing = ind["vol_decreasing"]
    enough_drop = ind["drop_from_max_pct"] >= drop_pct

    entry_signal = high_vol & vol_decreasing & enough_drop
    entry_signal = entry_signal.fillna(False)

    vol_expired = ind["vol_rank_pct"] < 40.0
    vol_expired = vol_expired.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_signal.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if bars_held >= hold_bars or vol_expired.iloc[i]:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits