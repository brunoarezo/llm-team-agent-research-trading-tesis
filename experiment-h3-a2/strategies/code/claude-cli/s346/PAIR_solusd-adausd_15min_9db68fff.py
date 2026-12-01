import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "sd_cap": (1.2, 3.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _compute(df_a, df_b, ventana, z_in, z_stop, sd_cap, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    s = np.log(close_a) - np.log(close_b)

    mu = s.rolling(ventana, min_periods=ventana).mean().shift(1)
    sd = s.rolling(ventana, min_periods=ventana).std().shift(1)

    eps = 1e-8
    z = (s - mu) / (sd + eps)

    regime_win = max(ventana * 4, ventana + 1)
    sd_median = sd.rolling(regime_win, min_periods=regime_win).median()
    regime_ok = sd <= (sd_cap * sd_median)

    return idx, s, mu, sd, z, regime_ok


def indicators(df_a, df_b, ventana, z_in, z_stop, sd_cap, hold_max):
    idx, s, mu, sd, z, regime_ok = _compute(
        df_a, df_b, ventana, z_in, z_stop, sd_cap, hold_max
    )
    out = pd.DataFrame(
        {
            "s": s,
            "mu": mu,
            "sd": sd,
            "z": z,
            "regime_ok": regime_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_stop, sd_cap, hold_max):
    idx, s, mu, sd, z, regime_ok = _compute(
        df_a, df_b, ventana, z_in, z_stop, sd_cap, hold_max
    )

    n = len(idx)
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    regime_vals = regime_ok.to_numpy()

    valid = ~np.isnan(z_vals) & regime_vals

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    position = 0  # 0 = flat, 1 = long spread, -1 = short spread
    bars_in_pos = 0
    prev_z = np.nan

    for i in range(n):
        zi = z_vals[i]
        valid_i = valid[i]

        if position == 0:
            if valid_i and zi < -z_in:
                position = 1
                bars_in_pos = 0
                entries_long_arr[i] = True
            elif valid_i and zi > z_in:
                position = -1
                bars_in_pos = 0
                entries_short_arr[i] = True
        elif position == 1:
            bars_in_pos += 1
            crossed_zero = (
                not np.isnan(prev_z) and not np.isnan(zi) and prev_z < 0 and zi >= 0
            )
            broke = (not np.isnan(zi)) and (zi < -z_stop)
            timed_out = bars_in_pos >= hold_max
            if crossed_zero or broke or timed_out:
                exits_long_arr[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            crossed_zero = (
                not np.isnan(prev_z) and not np.isnan(zi) and prev_z > 0 and zi <= 0
            )
            broke = (not np.isnan(zi)) and (zi > z_stop)
            timed_out = bars_in_pos >= hold_max
            if crossed_zero or broke or timed_out:
                exits_short_arr[i] = True
                position = 0
                bars_in_pos = 0

        if not np.isnan(zi):
            prev_z = zi

    entries_long = pd.Series(entries_long_arr, index=idx)
    exits_long = pd.Series(exits_long_arr, index=idx)
    entries_short = pd.Series(entries_short_arr, index=idx)
    exits_short = pd.Series(exits_short_arr, index=idx)

    return entries_long, exits_long, entries_short, exits_short