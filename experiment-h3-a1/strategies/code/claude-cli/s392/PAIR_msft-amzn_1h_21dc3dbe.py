import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.0, "float"),
    "disp_pct": (20, 90, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_win, z_in, z_out, disp_pct, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)

    mean = log_ratio.rolling(window=z_win, min_periods=z_win).mean()
    std = log_ratio.rolling(window=z_win, min_periods=z_win).std()

    zscore = (log_ratio - mean) / std.replace(0.0, np.nan)

    # Percentil histórico (expansivo, solo pasado) de la desviación típica
    # sobre los últimos 250 valores de std, usado para medir contracción/expansión
    disp_rank = std.rolling(window=250, min_periods=z_win).apply(
        lambda x: (x < x.iloc[-1]).sum() / len(x) * 100.0, raw=False
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["disp_rank"] = disp_rank
    out["disp_contracted"] = disp_rank <= disp_pct
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, disp_pct, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, disp_pct, hold_max)
    z = ind["zscore"]
    contracted = ind["disp_contracted"]

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    valid = z.notna() & contracted.notna()

    raw_long_entry = valid & contracted & (z < -z_in)
    raw_short_entry = valid & contracted & (z > z_in)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0

    z_vals = z.values
    long_entry_vals = raw_long_entry.values
    short_entry_vals = raw_short_entry.values

    for i in range(n):
        zi = z_vals[i]
        zi_valid = not math.isnan(zi) if zi is not None else False
        try:
            zi_valid = not np.isnan(zi)
        except TypeError:
            zi_valid = False

        if position == 0:
            if long_entry_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif short_entry_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            close_cond = zi_valid and (zi >= -z_out)
            time_cond = bars_in_pos >= hold_max
            if close_cond or time_cond:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            close_cond = zi_valid and (zi <= z_out)
            time_cond = bars_in_pos >= hold_max
            if close_cond or time_cond:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short