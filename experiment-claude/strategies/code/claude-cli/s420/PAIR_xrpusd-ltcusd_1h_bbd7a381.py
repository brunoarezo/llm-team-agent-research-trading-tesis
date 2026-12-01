import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_len": (30, 300, "int"),
    "z_in": (1.5, 3.0, "float"),
    "z_out": (0.0, 1.0, "float"),
    "hold_max": (12, 150, "int"),
    "vol_floor": (0.4, 1.2, "float"),
}


def indicators(df_a, df_b, z_len, z_in, z_out, hold_max, vol_floor):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    mean = log_spread.rolling(z_len, min_periods=z_len).mean()
    std = log_spread.rolling(z_len, min_periods=z_len).std()

    long_win = 4 * z_len
    std_long = log_spread.rolling(long_win, min_periods=long_win).std()

    z = (log_spread - mean) / std

    vol_ratio = std / std_long

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "mean": mean,
            "std": std,
            "std_long": std_long,
            "vol_ratio": vol_ratio,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_len, z_in, z_out, hold_max, vol_floor):
    ind = indicators(df_a, df_b, z_len, z_in, z_out, hold_max, vol_floor)
    z = ind["z"]
    vol_ok = ind["vol_ratio"] >= vol_floor

    valid = z.notna() & vol_ok

    cheap = valid & (z <= -z_in)
    expensive = valid & (z >= z_in)

    exit_cond = z.abs() <= z_out

    n = len(z)
    long_entries = pd.Series(False, index=z.index)
    long_exits = pd.Series(False, index=z.index)
    short_entries = pd.Series(False, index=z.index)
    short_exits = pd.Series(False, index=z.index)

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    z_vals = z.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values
    exit_vals = exit_cond.values
    valid_vals = valid.values

    for i in range(n):
        if position == 0:
            if cheap_vals[i]:
                position = 1
                bars_in_pos = 0
                long_entries.iloc[i] = True
            elif expensive_vals[i]:
                position = -1
                bars_in_pos = 0
                short_entries.iloc[i] = True
        else:
            bars_in_pos += 1
            do_exit = False
            if valid_vals[i] and exit_vals[i]:
                do_exit = True
            elif not valid_vals[i]:
                # if indicator becomes invalid (NaN), hold until timeout only
                do_exit = False
            if bars_in_pos >= hold_max:
                do_exit = True

            if do_exit:
                if position == 1:
                    long_exits.iloc[i] = True
                else:
                    short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits