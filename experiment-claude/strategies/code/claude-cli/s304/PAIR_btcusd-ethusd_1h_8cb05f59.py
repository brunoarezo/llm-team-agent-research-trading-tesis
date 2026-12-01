import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "lookback": (6, 72, "int"),
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (12, 240, "int"),
}


def _spread_z(df_a, df_b, lookback, z_window):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a - log_a.shift(lookback)
    r_b = log_b - log_b.shift(lookback)

    spread = r_a - r_b

    mean_s = spread.rolling(z_window, min_periods=z_window).mean()
    std_s = spread.rolling(z_window, min_periods=z_window).std()

    z = (spread - mean_s) / std_s

    # Usar solo información hasta la barra anterior (datos cerrados)
    z_prev = z.shift(1)
    std_prev = std_s.shift(1)

    # Percentil 20 histórico expandido de la desviación (sin mirar al futuro:
    # en cada punto se compara contra la distribución de std hasta esa barra)
    std_expanding_pct20 = std_prev.expanding(min_periods=z_window).quantile(0.20)

    return spread, mean_s, std_s, z, z_prev, std_prev, std_expanding_pct20


def indicators(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    spread, mean_s, std_s, z, z_prev, std_prev, std_pct20 = _spread_z(
        df_a, df_b, lookback, z_window
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean_s
    out["spread_std"] = std_s
    out["z"] = z
    out["z_prev"] = z_prev
    out["std_prev"] = std_prev
    out["std_expanding_pct20"] = std_pct20
    out["vol_filter_ok"] = std_prev > std_pct20
    return out


def generate_signals(df_a, df_b, lookback, z_window, z_entry, z_exit, hold_max):
    spread, mean_s, std_s, z, z_prev, std_prev, std_pct20 = _spread_z(
        df_a, df_b, lookback, z_window
    )

    n = len(df_a)
    idx = df_a.index

    vol_ok = (std_prev > std_pct20).fillna(False)

    valid = z_prev.notna() & std_pct20.notna()

    raw_long_entry = (z_prev < -z_entry) & vol_ok & valid
    raw_short_entry = (z_prev > z_entry) & vol_ok & valid
    exit_signal = (z_prev.abs() < z_exit) & valid

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    raw_long_entry_arr = raw_long_entry.to_numpy()
    raw_short_entry_arr = raw_short_entry.to_numpy()
    exit_signal_arr = exit_signal.to_numpy()

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if raw_long_entry_arr[i]:
                position = 1
                bars_in_pos = 0
                el[i] = True
            elif raw_short_entry_arr[i]:
                position = -1
                bars_in_pos = 0
                es[i] = True
        else:
            bars_in_pos += 1
            do_exit = exit_signal_arr[i] or (bars_in_pos >= hold_max)
            if do_exit:
                if position == 1:
                    xl[i] = True
                else:
                    xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short