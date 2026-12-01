import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_long": (60, 400, "int"),
    "pull_window": (5, 40, "int"),
    "pull_sigma": (0.5, 3.0, "float"),
    "vol_window": (40, 250, "int"),
    "hold_max": (5, 80, "int"),
}


def indicators(df, ma_long, pull_window, pull_sigma, vol_window, hold_max):
    close = df["close"]

    ma = close.rolling(ma_long, min_periods=ma_long).mean()
    ma_ref = ma.shift(max(ma_long // 4, 1))
    ma_rising = ma > ma_ref

    returns = close.pct_change()
    vol = returns.rolling(vol_window, min_periods=vol_window).std()

    roll_max_close = close.rolling(pull_window, min_periods=pull_window).max()
    roll_min_close = close.rolling(pull_window, min_periods=pull_window).min()

    pullback_pct = (roll_max_close - close) / roll_max_close
    threshold_pct = pull_sigma * vol

    trend_ok = (close > ma) & ma_rising
    pullback_ok = pullback_pct >= threshold_pct
    structure_ok = close > roll_min_close

    out = pd.DataFrame(index=df.index)
    out["ma_long"] = ma
    out["ma_ref"] = ma_ref
    out["ma_rising"] = ma_rising.astype(float)
    out["vol"] = vol
    out["roll_max_close"] = roll_max_close
    out["roll_min_close"] = roll_min_close
    out["pullback_pct"] = pullback_pct
    out["threshold_pct"] = threshold_pct
    out["trend_ok"] = trend_ok.astype(float)
    out["pullback_ok"] = pullback_ok.astype(float)
    out["structure_ok"] = structure_ok.astype(float)

    return out


def generate_signals(df, ma_long, pull_window, pull_sigma, vol_window, hold_max):
    close = df["close"]
    n = len(df)

    ind = indicators(df, ma_long, pull_window, pull_sigma, vol_window, hold_max)

    setup = (
        (ind["trend_ok"] > 0)
        & (ind["pullback_ok"] > 0)
        & (ind["structure_ok"] > 0)
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    ma_vals = ind["ma_long"].to_numpy()
    setup_vals = setup.to_numpy()

    in_position = False
    bars_in_trade = 0
    target_level = np.nan

    for t in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_vals[t]
            m = ma_vals[t]

            recovered = (not np.isnan(target_level)) and (c > target_level)
            trend_lost = (not np.isnan(m)) and (c < m)
            time_up = bars_in_trade >= hold_max

            if recovered or trend_lost or time_up:
                exits.iloc[t] = True
                in_position = False
                bars_in_trade = 0
                target_level = np.nan
        else:
            if t > 0 and setup_vals[t - 1]:
                entries.iloc[t] = True
                in_position = True
                bars_in_trade = 0
                target_level = ind["roll_max_close"].iloc[t - 1]

    return entries, exits