import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "calm_pct": (0.6, 0.95, "float"),
}


def indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, calm_pct):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)

    mean = log_spread.rolling(window=z_window, min_periods=z_window).mean()
    std = log_spread.rolling(window=z_window, min_periods=z_window).std()

    zscore = (log_spread - mean) / std.replace(0, np.nan)

    # Percentil histórico (expandido, solo con información pasada) de la
    # desviación típica del spread, usado como filtro de calma.
    std_percentile = std.expanding(min_periods=z_window).rank(pct=True)

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "mean": mean,
            "std": std,
            "zscore": zscore,
            "std_percentile": std_percentile,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, hold_max, calm_pct):
    ind = indicators(df_a, df_b, z_window, z_entry, z_exit, hold_max, calm_pct)
    z = ind["zscore"]
    calm = ind["std_percentile"] <= calm_pct

    valid = z.notna() & calm.notna()

    long_entry_raw = valid & calm & (z < -z_entry)
    short_entry_raw = valid & calm & (z > z_entry)

    exit_raw = z.notna() & (z.abs() < z_exit)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    long_entry_arr = long_entry_raw.to_numpy()
    short_entry_arr = short_entry_raw.to_numpy()
    exit_arr = exit_raw.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if long_entry_arr[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif short_entry_arr[i]:
                position = -1
                bars_in_pos = 0
                es[i] = True
        elif position == 1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                xl[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=df_a.index)
    exits_long = pd.Series(xl, index=df_a.index)
    entries_short = pd.Series(es, index=df_a.index)
    exits_short = pd.Series(xs, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short