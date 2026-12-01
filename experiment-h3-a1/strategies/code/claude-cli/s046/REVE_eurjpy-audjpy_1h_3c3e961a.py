import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lb": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (5, 100, "int"),
    "disp_max": (50.0, 95.0, "float"),
}


def indicators(df_a, df_b, lb, z_in, z_out, hold_max, disp_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    mean = spread.rolling(window=lb, min_periods=lb).mean()
    std = spread.rolling(window=lb, min_periods=lb).std(ddof=0)

    z = (spread - mean) / std
    z = z.replace([np.inf, -np.inf], np.nan)

    reg_n = lb * 5
    disp_percentile = std.rolling(window=reg_n, min_periods=lb).apply(
        lambda x: (x <= x[-1]).mean() * 100.0, raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["z"] = z
    out["disp_percentile"] = disp_percentile
    return out


def generate_signals(df_a, df_b, lb, z_in, z_out, hold_max, disp_max):
    ind = indicators(df_a, df_b, lb, z_in, z_out, hold_max, disp_max)
    z = ind["z"]
    disp_pct = ind["disp_percentile"]

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_stop = z_in + 1.5  # umbral de invalidacion, mas alejado que la entrada

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    disp_vals = disp_pct.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]

        if np.isnan(zi):
            bars_in_pos = bars_in_pos + 1 if position != 0 else 0
            continue

        regime_ok = (not np.isnan(di)) and (di <= disp_max)

        if position == 0:
            if regime_ok and zi < -z_in:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif regime_ok and zi > z_in:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if (abs(zi) < z_out) or (zi < -z_stop) or (bars_in_pos >= hold_max):
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if (abs(zi) < z_out) or (zi > z_stop) or (bars_in_pos >= hold_max):
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short