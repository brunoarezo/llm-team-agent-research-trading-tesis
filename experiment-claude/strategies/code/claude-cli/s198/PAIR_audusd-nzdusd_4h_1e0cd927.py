import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (40, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _aligned_log_ratio(df_a, df_b):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)
    log_ratio = np.log(close_a / close_b)
    return idx, log_ratio


def indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max):
    idx, log_ratio = _aligned_log_ratio(df_a, df_b)

    roll_mean = log_ratio.rolling(window=lookback, min_periods=lookback).mean()
    roll_std = log_ratio.rolling(window=lookback, min_periods=lookback).std()

    z = (log_ratio - roll_mean) / roll_std

    dispersion_window = lookback * 3
    std_median = roll_std.rolling(window=dispersion_window, min_periods=dispersion_window).median()
    wide_dispersion = roll_std > std_median

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["roll_mean"] = roll_mean
    out["roll_std"] = roll_std
    out["z"] = z
    out["std_median"] = std_median
    out["wide_dispersion"] = wide_dispersion.astype(float)
    out["z_entry_level"] = float(z_entry)
    out["z_exit_level"] = float(z_exit)
    out["z_stop_level"] = float(z_stop)

    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, z_stop, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["z"].to_numpy(copy=True)
    wide = ind["wide_dispersion"].to_numpy(copy=True)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z[i]
        wi = bool(wide[i]) if not np.isnan(wide[i]) else False

        if np.isnan(zi):
            continue

        if state == 0:
            if wi and zi < -z_entry:
                entries_long[i] = True
                state = 1
                bars_held = 0
            elif wi and zi > z_entry:
                entries_short[i] = True
                state = -1
                bars_held = 0

        elif state == 1:
            bars_held += 1
            az = abs(zi)
            if az < z_exit or az > z_stop or bars_held >= hold_max:
                exits_long[i] = True
                state = 0
                bars_held = 0

        elif state == -1:
            bars_held += 1
            az = abs(zi)
            if az < z_exit or az > z_stop or bars_held >= hold_max:
                exits_short[i] = True
                state = 0
                bars_held = 0

    entradas_largo = pd.Series(entries_long, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(exits_long, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entries_short, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(exits_short, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto