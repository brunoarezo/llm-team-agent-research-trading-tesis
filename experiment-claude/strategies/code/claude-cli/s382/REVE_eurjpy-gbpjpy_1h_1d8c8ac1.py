import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (40, 240, "int"),
    "z_in": (0.8, 2.5, "float"),
    "z_out": (0.05, 1.0, "float"),
    "hold_max": (12, 80, "int"),
    "vol_min": (0.5, 1.5, "float"),
}


def _spread_stats(df_a, df_b, z_len, vol_len=48):
    log_spread = np.log(df_a["close"]) - np.log(df_b["close"])

    mean = log_spread.rolling(z_len).mean().shift(1)
    std = log_spread.rolling(z_len).std().shift(1)
    z = (log_spread.shift(1) - mean) / std.replace(0, np.nan)

    spread_diff = log_spread.diff()
    recent_vol = spread_diff.rolling(vol_len).std().shift(1)
    long_median_vol = recent_vol.rolling(z_len * 4, min_periods=z_len).median().shift(1)
    vol_ratio = recent_vol / long_median_vol.replace(0, np.nan)

    return log_spread, mean, std, z, recent_vol, long_median_vol, vol_ratio


def indicators(df_a, df_b, z_len, z_in, z_out, hold_max, vol_min):
    log_spread, mean, std, z, recent_vol, long_median_vol, vol_ratio = _spread_stats(
        df_a, df_b, z_len
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["recent_vol"] = recent_vol
    out["long_median_vol"] = long_median_vol
    out["vol_ratio"] = vol_ratio
    out["vol_ok"] = vol_ratio >= vol_min
    return out


def generate_signals(df_a, df_b, z_len, z_in, z_out, hold_max, vol_min):
    ind = indicators(df_a, df_b, z_len, z_in, z_out, hold_max, vol_min)
    z = ind["zscore"]
    vol_ok = ind["vol_ok"].fillna(False)

    n = len(df_a)
    long_entry = pd.Series(False, index=df_a.index)
    long_exit = pd.Series(False, index=df_a.index)
    short_entry = pd.Series(False, index=df_a.index)
    short_exit = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    vol_vals = vol_ok.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_vals[i]
        valid = not np.isnan(zi)

        if position == 0:
            if valid and vi:
                if zi <= -z_in:
                    position = 1
                    bars_in_trade = 0
                    long_entry.iat[i] = True
                elif zi >= z_in:
                    position = -1
                    bars_in_trade = 0
                    short_entry.iat[i] = True
        else:
            bars_in_trade += 1
            exit_now = False
            if valid:
                if position == 1 and zi >= -z_out:
                    exit_now = True
                elif position == -1 and zi <= z_out:
                    exit_now = True
            if bars_in_trade >= hold_max:
                exit_now = True

            if exit_now:
                if position == 1:
                    long_exit.iat[i] = True
                else:
                    short_exit.iat[i] = True
                position = 0
                bars_in_trade = 0

    return long_entry, long_exit, short_entry, short_exit