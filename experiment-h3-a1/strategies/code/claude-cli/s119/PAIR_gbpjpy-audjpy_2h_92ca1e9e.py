import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 60, "int"),
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "max_hold": (5, 100, "int"),
}


def indicators(df_a, df_b, lookback, z_n, z_entry, z_exit, max_hold):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    # Retorno acumulado de cada pata sobre las últimas `lookback` barras cerradas.
    ret_a = close_a / close_a.shift(lookback) - 1.0
    ret_b = close_b / close_b.shift(lookback) - 1.0

    # Diferencial de retornos acumulados: gbpjpy (A) menos audjpy (B).
    diff = ret_a - ret_b

    diff_mean = diff.rolling(window=z_n).mean()
    diff_std = diff.rolling(window=z_n).std()

    zscore = (diff - diff_mean) / diff_std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "diff": diff,
            "diff_mean": diff_mean,
            "diff_std": diff_std,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_n, z_entry, z_exit, max_hold):
    ind = indicators(df_a, df_b, lookback, z_n, z_entry, z_exit, max_hold)
    z = ind["zscore"]

    entries_long = pd.Series(False, index=z.index)
    exits_long = pd.Series(False, index=z.index)
    entries_short = pd.Series(False, index=z.index)
    exits_short = pd.Series(False, index=z.index)

    z_vals = z.values
    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    for i in range(len(z_vals)):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if state == 0:
            if zi < -z_entry:
                entries_long.iloc[i] = True
                state = 1
                bars_held = 0
            elif zi > z_entry:
                entries_short.iloc[i] = True
                state = -1
                bars_held = 0
        else:
            bars_held += 1
            if state == 1:
                if abs(zi) < z_exit or bars_held >= max_hold:
                    exits_long.iloc[i] = True
                    state = 0
                    bars_held = 0
            elif state == -1:
                if abs(zi) < z_exit or bars_held >= max_hold:
                    exits_short.iloc[i] = True
                    state = 0
                    bars_held = 0

    return entries_long, exits_long, entries_short, exits_short