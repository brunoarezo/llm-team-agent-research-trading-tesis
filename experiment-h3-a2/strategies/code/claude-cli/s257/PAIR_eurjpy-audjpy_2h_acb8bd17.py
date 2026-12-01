import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "pct_entry": (2.0, 40.0, "float"),
    "disp_mult": (0.5, 2.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, lookback, pct_entry, disp_mult, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    r = r.reindex(df_a.index)

    roll_median = r.rolling(window=lookback, min_periods=lookback).median()
    q_low = max(0.0, min(1.0, pct_entry / 100.0))
    q_high = max(0.0, min(1.0, 1.0 - pct_entry / 100.0))
    pct_low = r.rolling(window=lookback, min_periods=lookback).quantile(q_low)
    pct_high = r.rolling(window=lookback, min_periods=lookback).quantile(q_high)

    diffs = r.diff()
    disp = diffs.rolling(window=lookback, min_periods=lookback).std()
    disp_median = disp.rolling(window=lookback, min_periods=lookback).median()
    disp_threshold = disp_median * disp_mult

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["roll_median"] = roll_median
    out["pct_low"] = pct_low
    out["pct_high"] = pct_high
    out["disp"] = disp
    out["disp_median"] = disp_median
    out["disp_threshold"] = disp_threshold
    return out


def generate_signals(df_a, df_b, lookback, pct_entry, disp_mult, hold_max):
    ind = indicators(df_a, df_b, lookback, pct_entry, disp_mult, hold_max)

    r = ind["r"]
    roll_median = ind["roll_median"]
    pct_low = ind["pct_low"]
    pct_high = ind["pct_high"]
    disp = ind["disp"]
    disp_threshold = ind["disp_threshold"]

    n = len(r)
    idx = r.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0
    bars_held = 0

    for i in range(n):
        valid = (
            not np.isnan(r.iloc[i])
            and not np.isnan(roll_median.iloc[i])
            and not np.isnan(pct_low.iloc[i])
            and not np.isnan(pct_high.iloc[i])
            and not np.isnan(disp.iloc[i])
            and not np.isnan(disp_threshold.iloc[i])
        )

        if position != 0:
            bars_held += 1

            cross_back = False
            if valid:
                if position == 1 and r.iloc[i] >= roll_median.iloc[i]:
                    cross_back = True
                elif position == -1 and r.iloc[i] <= roll_median.iloc[i]:
                    cross_back = True

            if cross_back or bars_held >= hold_max:
                if position == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                position = 0
                bars_held = 0
            continue

        if not valid:
            continue

        wide_enough = disp.iloc[i] > disp_threshold.iloc[i]
        cheap = wide_enough and r.iloc[i] < pct_low.iloc[i]
        expensive = wide_enough and r.iloc[i] > pct_high.iloc[i]

        if cheap:
            entradas_largo.iloc[i] = True
            position = 1
            bars_held = 0
        elif expensive:
            entradas_corto.iloc[i] = True
            position = -1
            bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto