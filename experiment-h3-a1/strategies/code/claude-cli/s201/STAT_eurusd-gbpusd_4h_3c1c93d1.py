import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "anchor_win": (100, 500, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_win, anchor_win, z_in, z_out, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    s = np.log(close_a) - np.log(close_b)
    spread_mean = s.rolling(z_win, min_periods=z_win).mean()
    spread_std = s.rolling(z_win, min_periods=z_win).std()
    z = (s - spread_mean) / spread_std

    disp_median = spread_std.rolling(anchor_win, min_periods=anchor_win).median()
    regime_ok = (spread_std > disp_median).astype(float)

    out = pd.DataFrame(index=idx)
    out["s"] = s
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["disp_median"] = disp_median
    out["regime_ok"] = regime_ok
    out["z_in_upper"] = z_in
    out["z_in_lower"] = -z_in
    out["z_out_upper"] = z_out
    out["z_out_lower"] = -z_out

    out = out.reindex(df_a.index)
    return out


def generate_signals(df_a, df_b, z_win, anchor_win, z_in, z_out, hold_max):
    ind = indicators(df_a, df_b, z_win, anchor_win, z_in, z_out, hold_max)
    idx = df_a.index

    z = ind["z"].values
    spread_std = ind["spread_std"].values
    disp_median = ind["disp_median"].values

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        sstd = spread_std[i]
        dmed = disp_median[i]
        valid = not (math.isnan(zi) or math.isnan(sstd) or math.isnan(dmed))

        if position == 0:
            if valid:
                regime_ok = sstd > dmed
                if regime_ok and zi < -z_in:
                    entries_long[i] = True
                    position = 1
                    bars_in_pos = 0
                elif regime_ok and zi > z_in:
                    entries_short[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            timeout = bars_in_pos >= hold_max

            if position == 1:
                revert = valid and zi > -z_out
                if revert or timeout:
                    exits_long[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                revert = valid and zi < z_out
                if revert or timeout:
                    exits_short[i] = True
                    position = 0
                    bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short