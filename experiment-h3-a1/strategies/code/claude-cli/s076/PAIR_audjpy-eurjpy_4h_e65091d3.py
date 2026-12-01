import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_beta": (30, 180, "int"),
    "ventana_z": (20, 150, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, lookback_beta, ventana_z, entry_z, exit_z, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Beta rodante causal: usa solo las lookback_beta barras cerradas hasta t.
    cov_ab = log_a.rolling(lookback_beta).cov(log_b)
    var_b = log_b.rolling(lookback_beta).var()
    beta = cov_ab / var_b

    spread = log_a - beta * log_b
    mean_spread = spread.rolling(ventana_z).mean()
    std_spread = spread.rolling(ventana_z).std()
    zscore = (spread - mean_spread) / std_spread

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "beta": beta,
            "spread": spread,
            "mean_spread": mean_spread,
            "std_spread": std_spread,
            "zscore": zscore,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, lookback_beta, ventana_z, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback_beta, ventana_z, entry_z, exit_z, hold_max)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if not np.isfinite(zi):
            continue

        if position == 0:
            if zi <= -entry_z:
                entries_long.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi >= entry_z:
                entries_short.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if zi >= -exit_z or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if zi <= exit_z or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short