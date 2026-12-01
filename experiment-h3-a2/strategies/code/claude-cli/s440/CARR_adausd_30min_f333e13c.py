import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (10, 60, "int"),
    "drawdown_pct": (0.02, 0.10, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_bars": (10, 60, "int"),
}


def indicators(df, lookback_bars, drawdown_pct, vol_mult, hold_bars):
    close = df["close"]
    volume = df["volume"]

    cum_return = close / close.shift(lookback_bars) - 1.0

    vol_ma4 = volume.rolling(4).mean()
    vol_median200 = volume.rolling(200).median()
    vol_ratio = vol_ma4 / vol_median200

    not_accel_down = (close >= close.shift(1)).astype(float)

    rolling_max_prior = close.shift(1).rolling(lookback_bars).max()

    out = pd.DataFrame(index=df.index)
    out["cum_return"] = cum_return
    out["vol_ratio"] = vol_ratio
    out["not_accel_down"] = not_accel_down
    out["rolling_max_prior"] = rolling_max_prior
    return out


def generate_signals(df, lookback_bars, drawdown_pct, vol_mult, hold_bars):
    close = df["close"]
    ind = indicators(df, lookback_bars, drawdown_pct, vol_mult, hold_bars)

    cond_drawdown = ind["cum_return"] <= -drawdown_pct
    cond_volume = ind["vol_ratio"] >= vol_mult
    cond_not_accel_down = ind["not_accel_down"] >= 1.0

    raw_entry = cond_drawdown & cond_volume & cond_not_accel_down
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_level = np.nan

    n = len(df)
    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                if i + 1 < n:
                    entries.iloc[i + 1] = True
                    in_position = True
                    entry_idx = i + 1
                    target_level = ind["rolling_max_prior"].iloc[i]
        else:
            bars_held = i - entry_idx
            time_exit = bars_held >= hold_bars
            base_closed = (not np.isnan(target_level)) and (close.iloc[i] >= target_level)

            if time_exit or base_closed:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan

    return entries, exits