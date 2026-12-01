import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (20, 120, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a / close_b)
    media_movil = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv_est = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desv_est_safe = desv_est.replace(0.0, np.nan)
    z_score = (log_ratio - media_movil) / desv_est_safe

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media_movil": media_movil,
            "desv_est": desv_est,
            "z_score": z_score,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop, hold_max)
    z = ind["z_score"]
    idx = z.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0
    bars_held = 0

    z_vals = z.to_numpy()
    n = len(z_vals)

    for i in range(n):
        zt = z_vals[i]
        if math.isnan(zt):
            continue

        if position == 0:
            if zt < -z_in:
                entries_long.iat[i] = True
                position = 1
                bars_held = 0
            elif zt > z_in:
                entries_short.iat[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            if position == 1:
                if abs(zt) < z_out or zt < -z_stop or bars_held >= hold_max:
                    exits_long.iat[i] = True
                    position = 0
                    bars_held = 0
            elif position == -1:
                if abs(zt) < z_out or zt > z_stop or bars_held >= hold_max:
                    exits_short.iat[i] = True
                    position = 0
                    bars_held = 0

    return entries_long, exits_long, entries_short, exits_short