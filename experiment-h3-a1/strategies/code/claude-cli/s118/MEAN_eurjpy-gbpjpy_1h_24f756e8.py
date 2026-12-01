import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "disloc_n": (2, 20, "int"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, z_n, z_in, z_out, disloc_n, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    s = np.log(close_a) - np.log(close_b)
    mean_s = s.rolling(window=z_n, min_periods=z_n).mean()
    std_s = s.rolling(window=z_n, min_periods=z_n).std()

    z = (s - mean_s) / std_s

    half = z_in / 2.0
    was_below_half = z.abs().shift(1) < half
    # ¿en algún punto de las últimas disloc_n barras (excluyendo la actual)
    # el |z| estaba por debajo de z_in/2?
    recently_calm = (
        was_below_half.rolling(window=disloc_n, min_periods=1).max().astype(bool)
    )

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["mean_spread"] = mean_s
    out["std_spread"] = std_s
    out["z"] = z
    out["recently_calm"] = recently_calm
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, disloc_n, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, disloc_n, hold_max)
    z = ind["z"]
    recently_calm = ind["recently_calm"]

    index = df_a.index
    n = len(index)

    entries_long = pd.Series(False, index=index)
    exits_long = pd.Series(False, index=index)
    entries_short = pd.Series(False, index=index)
    exits_short = pd.Series(False, index=index)

    z_vals = z.to_numpy()
    calm_vals = recently_calm.to_numpy()

    valid = ~np.isnan(z_vals)

    raw_long_trigger = valid & (z_vals < -z_in) & calm_vals
    raw_short_trigger = valid & (z_vals > z_in) & calm_vals
    exit_signal = valid & (np.abs(z_vals) < z_out)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    entries_long_arr = np.zeros(n, dtype=bool)
    exits_long_arr = np.zeros(n, dtype=bool)
    entries_short_arr = np.zeros(n, dtype=bool)
    exits_short_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if position == 0:
            if raw_long_trigger[i]:
                entries_long_arr[i] = True
                position = 1
                bars_in_pos = 0
            elif raw_short_trigger[i]:
                entries_short_arr[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            do_exit = exit_signal[i] or (bars_in_pos >= hold_max)
            if do_exit:
                if position == 1:
                    exits_long_arr[i] = True
                else:
                    exits_short_arr[i] = True
                position = 0
                bars_in_pos = 0

    entries_long[:] = entries_long_arr
    exits_long[:] = exits_long_arr
    entries_short[:] = entries_short_arr
    exits_short[:] = exits_short_arr

    return entries_long, exits_long, entries_short, exits_short