import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (40, 300, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
    "vol_max": (1.2, 3.0, "float"),
}


def indicators(df_a, df_b, ventana, k, hold_max, vol_max):
    d = df_a["close"] - df_b["close"]

    mean_d = d.rolling(ventana, min_periods=ventana).mean()
    std_d = d.rolling(ventana, min_periods=ventana).std(ddof=0)
    std_med = std_d.rolling(ventana, min_periods=ventana).median()
    vol_ratio = std_d / std_med

    upper = mean_d + k * std_d
    lower = mean_d - k * std_d

    out = pd.DataFrame(
        {
            "d": d,
            "mean_d": mean_d,
            "std_d": std_d,
            "std_med": std_med,
            "vol_ratio": vol_ratio,
            "upper": upper,
            "lower": lower,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, k, hold_max, vol_max):
    ind = indicators(df_a, df_b, ventana, k, hold_max, vol_max)
    d = ind["d"]
    mean_d = ind["mean_d"]
    lower = ind["lower"]
    upper = ind["upper"]
    vol_ratio = ind["vol_ratio"]

    idx = d.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    d_vals = d.values
    mean_vals = mean_d.values
    lower_vals = lower.values
    upper_vals = upper.values
    volr_vals = vol_ratio.values

    for i in range(n):
        di = d_vals[i]
        mi = mean_vals[i]
        li = lower_vals[i]
        ui = upper_vals[i]
        vi = volr_vals[i]

        if np.isnan(mi) or np.isnan(li) or np.isnan(ui) or np.isnan(vi):
            continue

        if state == 0:
            filtro_ok = vi <= vol_max
            if filtro_ok and di < li:
                entries_long.iat[i] = True
                state = 1
                bars_in_pos = 0
            elif filtro_ok and di > ui:
                entries_short.iat[i] = True
                state = -1
                bars_in_pos = 0

        elif state == 1:
            bars_in_pos += 1
            if di >= mi or bars_in_pos >= hold_max:
                exits_long.iat[i] = True
                state = 0
                bars_in_pos = 0

        elif state == -1:
            bars_in_pos += 1
            if di <= mi or bars_in_pos >= hold_max:
                exits_short.iat[i] = True
                state = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short