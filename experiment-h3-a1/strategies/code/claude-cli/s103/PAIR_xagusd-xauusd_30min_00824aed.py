import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (4, 48, "int"),
    "zwin_bars": (50, 400, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.2, "float"),
    "hold_max": (4, 96, "int"),
}


def _core(df_a, df_b, lookback_bars, zwin_bars):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a - log_a.shift(lookback_bars)
    r_b = log_b - log_b.shift(lookback_bars)

    d = r_b - r_a

    mean_d = d.rolling(zwin_bars).mean()
    std_d = d.rolling(zwin_bars).std()

    z_d = (d - mean_d) / std_d

    calm_threshold = std_d.rolling(200).median()

    return r_a, r_b, d, mean_d, std_d, z_d, calm_threshold


def indicators(df_a, df_b, lookback_bars, zwin_bars, entry_z, exit_z, hold_max):
    r_a, r_b, d, mean_d, std_d, z_d, calm_threshold = _core(df_a, df_b, lookback_bars, zwin_bars)

    out = pd.DataFrame(index=df_a.index)
    out["r_xau"] = r_a
    out["r_xag"] = r_b
    out["d"] = d
    out["mean_d"] = mean_d
    out["std_d"] = std_d
    out["z_d"] = z_d
    out["calm_threshold"] = calm_threshold
    out["is_calm"] = std_d < calm_threshold
    return out


def generate_signals(df_a, df_b, lookback_bars, zwin_bars, entry_z, exit_z, hold_max):
    r_a, r_b, d, mean_d, std_d, z_d, calm_threshold = _core(df_a, df_b, lookback_bars, zwin_bars)

    is_calm = std_d < calm_threshold
    valid = z_d.notna() & calm_threshold.notna()

    cheap = valid & is_calm & (z_d < -entry_z)   # spread barato -> largo (comprar B/xag, vender A/xau)
    expensive = valid & is_calm & (z_d > entry_z)  # spread caro -> corto

    inside_band = z_d.abs() < exit_z

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    cheap_arr = cheap.to_numpy()
    expensive_arr = expensive.to_numpy()
    inside_arr = inside_band.to_numpy()
    valid_arr = valid.to_numpy()

    for i in range(n):
        if not valid_arr[i]:
            continue

        if position == 0:
            if cheap_arr[i]:
                position = 1
                bars_in_pos = 0
                entries_long.iloc[i] = True
            elif expensive_arr[i]:
                position = -1
                bars_in_pos = 0
                entries_short.iloc[i] = True
        else:
            bars_in_pos += 1
            close_now = inside_arr[i] or bars_in_pos >= hold_max
            if close_now:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short