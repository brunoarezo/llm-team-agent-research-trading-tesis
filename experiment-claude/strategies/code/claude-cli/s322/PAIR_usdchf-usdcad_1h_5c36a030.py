import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "vol_pct": (30.0, 90.0, "float"),
    "hold_max": (20, 300, "int"),
}


def _compute_core(df_a, df_b, z_win, vol_pct):
    a = df_a["close"].astype(float)
    b = df_b["close"].astype(float)
    a, b = a.align(b, join="inner")

    log_a = np.log(a)
    log_b = np.log(b)
    spread = log_a - log_b

    mean = spread.rolling(z_win, min_periods=z_win).mean()
    std = spread.rolling(z_win, min_periods=z_win).std()
    z = (spread - mean) / std.replace(0.0, np.nan)

    vol_lookback = int(z_win * 4)
    vol_threshold = std.rolling(vol_lookback, min_periods=z_win).quantile(vol_pct / 100.0)

    return spread, mean, std, z, vol_threshold


def indicators(df_a, df_b, z_win, z_in, z_out, vol_pct, hold_max):
    spread, mean, std, z, vol_threshold = _compute_core(df_a, df_b, z_win, vol_pct)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["vol_threshold"] = vol_threshold
    out["low_vol_regime"] = std < vol_threshold
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, vol_pct, hold_max):
    spread, mean, std, z, vol_threshold = _compute_core(df_a, df_b, z_win, vol_pct)
    idx = spread.index
    n = len(idx)

    low_vol = (std < vol_threshold).fillna(False)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    low_vol_vals = low_vol.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zv = z_vals[i]
        lv = low_vol_vals[i]
        valid = not np.isnan(zv)

        if position == 0:
            if valid and lv:
                if zv < -z_in:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zv > z_in:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (valid and abs(zv) < z_out) or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (valid and abs(zv) < z_out) or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short