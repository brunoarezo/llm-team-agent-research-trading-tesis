import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (60, 200, "int"),
    "n_corto": (10, 40, "int"),
    "n_pull": (3, 20, "int"),
    "n_slope": (10, 60, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_largo, n_corto, n_pull, n_slope, hold_max):
    close = df["close"]

    sma_largo = close.rolling(n_largo).mean()
    sma_corto = close.rolling(n_corto).mean()

    slope_ref = int(max(1, n_slope // 4))
    sma_largo_prev = sma_largo.shift(slope_ref)
    sma_largo_slope = sma_largo - sma_largo_prev

    pull_ret = close.pct_change(n_pull)

    trend_up = (close > sma_largo) & (sma_largo_slope > 0)
    weakness = (close < sma_corto) & (pull_ret < 0)

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["sma_largo_slope"] = sma_largo_slope
    out["pull_ret"] = pull_ret
    out["trend_up"] = trend_up.astype(float)
    out["weakness"] = weakness.astype(float)
    return out


def generate_signals(df, n_largo, n_corto, n_pull, n_slope, hold_max):
    close = df["close"]
    ind = indicators(df, n_largo, n_corto, n_pull, n_slope, hold_max)

    condition = (ind["trend_up"] > 0) & (ind["weakness"] > 0)
    condition = condition.fillna(False)

    prev_condition = condition.shift(1).fillna(False)
    raw_entry = condition & (~prev_condition)

    sma_largo = ind["sma_largo"]
    sma_corto = ind["sma_corto"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_ok = raw_entry.values
    close_v = close.values
    sma_largo_v = sma_largo.values
    sma_corto_v = sma_corto.values

    for i in range(n):
        if not in_position:
            if entry_ok[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            invalidated = (
                not np.isnan(sma_largo_v[i]) and close_v[i] < sma_largo_v[i]
            )
            recovered = (
                not np.isnan(sma_corto_v[i]) and close_v[i] > sma_corto_v[i]
            )
            timed_out = bars_in_trade >= hold_max

            if invalidated or recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits