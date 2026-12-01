import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_anchor": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "min_vol": (0.3, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, n_anchor, entry_z, stop_z, min_vol, hold_max):
    idx = df_a.index

    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].reindex(idx).astype(float).ffill()

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    mean_a = log_a.rolling(window=n_anchor, min_periods=n_anchor).mean()
    std_a = log_a.rolling(window=n_anchor, min_periods=n_anchor).std(ddof=0)
    z_a = (log_a - mean_a) / std_a

    mean_b = log_b.rolling(window=n_anchor, min_periods=n_anchor).mean()
    std_b = log_b.rolling(window=n_anchor, min_periods=n_anchor).std(ddof=0)
    z_b = (log_b - mean_b) / std_b

    # z_audusd + z_usdcad: usdcad cotiza invertido respecto a la exposicion
    # de materias primas, por lo que la suma cancela el factor dolar comun.
    spread = z_a + z_b

    spread_std = spread.rolling(window=n_anchor, min_periods=n_anchor).std(ddof=0)
    long_window = 4 * n_anchor
    spread_std_median = spread_std.rolling(window=long_window, min_periods=long_window).median()

    vol_ratio = spread_std / spread_std_median
    vol_ok = vol_ratio > min_vol

    out = pd.DataFrame(index=idx)
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["spread_std"] = spread_std
    out["spread_std_median"] = spread_std_median
    out["vol_ratio"] = vol_ratio
    out["vol_ok"] = vol_ok
    out["entry_threshold"] = float(entry_z)
    out["stop_threshold"] = float(stop_z)
    out["hold_max_bars"] = float(hold_max)

    return out


def generate_signals(df_a, df_b, n_anchor, entry_z, stop_z, min_vol, hold_max):
    ind = indicators(df_a, df_b, n_anchor, entry_z, stop_z, min_vol, hold_max)

    idx = ind.index
    n = len(idx)

    s = ind["spread"]
    s_prev = s.shift(1)

    # Cruce desde arriba hacia la zona barata (< -entry_z): abre largo del spread.
    cross_down_entry = (s_prev >= -entry_z) & (s < -entry_z)
    # Cruce desde abajo hacia la zona cara (> +entry_z): abre corto del spread.
    cross_up_entry = (s_prev <= entry_z) & (s > entry_z)

    s_vals = s.to_numpy(copy=True)
    vol_ok_vals = ind["vol_ok"].to_numpy(copy=True)
    cross_down_vals = cross_down_entry.to_numpy(copy=True)
    cross_up_vals = cross_up_entry.to_numpy(copy=True)

    entry_long = np.zeros(n, dtype=bool)
    exit_long = np.zeros(n, dtype=bool)
    entry_short = np.zeros(n, dtype=bool)
    exit_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo del spread, -1 = corto del spread
    entry_idx = -1

    for i in range(n):
        exited_this_bar = False
        si = s_vals[i]

        if position == 1 and not np.isnan(si):
            bars_held = i - entry_idx
            if si >= 0.0 or abs(si) > stop_z or bars_held >= hold_max:
                exit_long[i] = True
                position = 0
                exited_this_bar = True
        elif position == -1 and not np.isnan(si):
            bars_held = i - entry_idx
            if si <= 0.0 or abs(si) > stop_z or bars_held >= hold_max:
                exit_short[i] = True
                position = 0
                exited_this_bar = True

        if position == 0 and not exited_this_bar and vol_ok_vals[i]:
            if cross_down_vals[i]:
                entry_long[i] = True
                position = 1
                entry_idx = i
            elif cross_up_vals[i]:
                entry_short[i] = True
                position = -1
                entry_idx = i

    entries_long = pd.Series(entry_long, index=idx)
    exits_long = pd.Series(exit_long, index=idx)
    entries_short = pd.Series(entry_short, index=idx)
    exits_short = pd.Series(exit_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short