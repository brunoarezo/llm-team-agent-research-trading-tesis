import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_anchor": (10, 90, "int"),
    "k_in": (0.8, 3.0, "float"),
}


def indicators(df, w_anchor, k_in):
    close = df["close"]

    m = close.rolling(window=w_anchor, min_periods=w_anchor).mean()
    d = (close - m) / m
    s = d.rolling(window=w_anchor, min_periods=w_anchor).std(ddof=0)
    z = d / s

    out = pd.DataFrame(index=df.index)
    out["m_anchor"] = m
    out["d_resid"] = d
    out["s_resid"] = s
    out["z_resid"] = z
    return out


def generate_signals(df, w_anchor, k_in):
    ind = indicators(df, w_anchor, k_in)
    z = ind["z_resid"]

    hour = pd.Series(df.index, index=df.index).apply(
        lambda ts: ts.hour if hasattr(ts, "hour") else np.nan
    )
    not_midnight = hour != 0
    tradable = not_midnight & z.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    max_bars = 12

    z_vals = z.values
    tradable_vals = tradable.values

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            exit_condition = (not np.isnan(z_vals[i]) and z_vals[i] >= 0.0) or (
                bars_in_pos >= max_bars
            )
            if exit_condition:
                if tradable_vals[i]:
                    exits.iat[i] = True
                    in_position = False
                    bars_in_pos = 0
                # si no es operable (00:00), se posterga: se intenta en barras
                # siguientes hasta encontrar una barra operable
            continue

        if not tradable_vals[i]:
            continue

        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if zi <= -k_in:
            entries.iat[i] = True
            in_position = True
            bars_in_pos = 0

    return entries, exits