import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (6, 30, "int"),
    "vol_win": (10, 60, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (12, 60, "int"),
}


def _norm_return(df, lookback_bars, vol_win):
    log_close = np.log(df["close"])
    r = log_close - log_close.shift(lookback_bars)
    ret1 = log_close.diff()
    vol = ret1.rolling(vol_win).std()
    r_norm = r / (vol * np.sqrt(lookback_bars))
    return r_norm


def indicators(df_a, df_b, lookback_bars, vol_win, entry_z, exit_z, hold_max):
    r1_norm = _norm_return(df_a, lookback_bars, vol_win)
    r2_norm = _norm_return(df_b, lookback_bars, vol_win)
    d = r1_norm - r2_norm

    out = pd.DataFrame(index=df_a.index)
    out["r1_norm"] = r1_norm
    out["r2_norm"] = r2_norm
    out["d"] = d
    out["entry_threshold"] = entry_z
    out["exit_threshold"] = exit_z
    return out


def generate_signals(df_a, df_b, lookback_bars, vol_win, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback_bars, vol_win, entry_z, exit_z, hold_max)
    d = ind["d"]

    n = len(d)
    entries_long = pd.Series(False, index=d.index)
    exits_long = pd.Series(False, index=d.index)
    entries_short = pd.Series(False, index=d.index)
    exits_short = pd.Series(False, index=d.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    d_vals = d.values

    for i in range(n):
        val = d_vals[i]

        if np.isnan(val):
            continue

        if position == 0:
            if val < -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif val > entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = (abs(val) < exit_z) or (bars_in_pos >= hold_max)
            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short