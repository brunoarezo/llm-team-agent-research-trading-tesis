import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_z": (60, 400, "int"),
    "mom_bars": (2, 20, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.2, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, lookback_z, mom_bars, entry_z, exit_z, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    mean = spread.rolling(lookback_z, min_periods=lookback_z).mean()
    std = spread.rolling(lookback_z, min_periods=lookback_z).std()
    z = (spread - mean) / std.replace(0.0, np.nan)

    spread_change = spread.diff(mom_bars)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["z"] = z
    out["spread_change"] = spread_change
    return out


def generate_signals(df_a, df_b, lookback_z, mom_bars, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback_z, mom_bars, entry_z, exit_z, hold_max)
    z = ind["z"]
    spread_change = ind["spread_change"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    chg_vals = spread_change.to_numpy()

    position = 0  # 0 flat, 1 long spread, -1 short spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ci = chg_vals[i]
        valid = not (np.isnan(zi) or np.isnan(ci))

        if position == 0:
            if valid:
                if zi < -entry_z and ci < 0.0:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > entry_z and ci > 0.0:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            should_exit = bars_in_pos >= hold_max
            if valid and abs(zi) < exit_z:
                should_exit = True
            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short