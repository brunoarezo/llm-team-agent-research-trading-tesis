import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (10, 22, "int"),
    "umbral_ret": (0.5, 4.0, "float"),
    "vol_window": (10, 60, "int"),
    "hold_bars": (1, 15, "int"),
}


def indicators(df, hora_cierre, umbral_ret, vol_window, hold_bars):
    ret = df["close"].pct_change()
    rolling_std = ret.rolling(vol_window, min_periods=vol_window).std()
    zscore = ret / rolling_std.replace(0, np.nan)

    is_friday = (df.index.dayofweek == 4).astype(float)
    is_close_hour = (df.index.hour == hora_cierre).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["rolling_std"] = rolling_std
    out["zscore"] = zscore
    out["is_friday"] = is_friday
    out["is_close_hour"] = is_close_hour
    return out


def generate_signals(df, hora_cierre, umbral_ret, vol_window, hold_bars):
    ret = df["close"].pct_change()
    rolling_std = ret.rolling(vol_window, min_periods=vol_window).std()
    zscore = ret / rolling_std.replace(0, np.nan)

    is_friday = df.index.dayofweek == 4
    is_close_hour = df.index.hour == hora_cierre

    entries_mask = is_friday & is_close_hour & zscore.notna().to_numpy() & (zscore >= -umbral_ret).to_numpy()

    n = len(df)
    entries_arr = np.asarray(entries_mask, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    entry_idx = np.flatnonzero(entries_arr)
    exit_pos = entry_idx + hold_bars
    valid = exit_pos < n

    entries_arr[entry_idx[~valid]] = False
    exit_pos = exit_pos[valid]
    exits_arr[exit_pos] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits