import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_window": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "max_hold": (10, 300, "int"),
    "min_vol": (0.3, 1.5, "float"),
}


def _spread_stats(df_a, df_b, z_window):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a + log_b

    mean = spread.rolling(window=z_window, min_periods=z_window).mean()
    std = spread.rolling(window=z_window, min_periods=z_window).std()

    mean_shifted = mean.shift(1)
    std_shifted = std.shift(1)

    z = (spread - mean_shifted) / std_shifted

    vol_ref = std.rolling(window=500, min_periods=50).mean()
    vol_ref_shifted = vol_ref.shift(1)

    return spread, mean_shifted, std_shifted, z, vol_ref_shifted


def indicators(df_a, df_b, z_window, z_entry, z_exit, max_hold, min_vol):
    spread, mean_shifted, std_shifted, z, vol_ref_shifted = _spread_stats(
        df_a, df_b, z_window
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean_shifted
    out["spread_std"] = std_shifted
    out["zscore"] = z
    out["vol_ref"] = vol_ref_shifted
    out["vol_ratio"] = std_shifted / vol_ref_shifted
    return out


def generate_signals(df_a, df_b, z_window, z_entry, z_exit, max_hold, min_vol):
    spread, mean_shifted, std_shifted, z, vol_ref_shifted = _spread_stats(
        df_a, df_b, z_window
    )

    valid = z.notna() & vol_ref_shifted.notna()
    vol_ok = valid & (std_shifted > (min_vol * vol_ref_shifted))

    entries_long = valid & vol_ok & (z < -z_entry)
    entries_short = valid & vol_ok & (z > z_entry)

    # Nunca largo y corto a la vez
    entries_long = entries_long & ~entries_short

    exits_cross = valid & (z.abs() < z_exit)

    n = len(df_a)
    exits_long = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    in_long = False
    in_short = False
    bars_in_pos = 0

    idx = df_a.index
    el = entries_long.values
    es = entries_short.values
    ex = exits_cross.values
    out_el = np.zeros(n, dtype=bool)
    out_es = np.zeros(n, dtype=bool)
    out_xl = np.zeros(n, dtype=bool)
    out_xs = np.zeros(n, dtype=bool)

    for i in range(n):
        # Procesar salidas primero si estamos en posicion
        if in_long:
            bars_in_pos += 1
            if ex[i] or bars_in_pos >= max_hold:
                out_xl[i] = True
                in_long = False
                bars_in_pos = 0
        elif in_short:
            bars_in_pos += 1
            if ex[i] or bars_in_pos >= max_hold:
                out_xs[i] = True
                in_short = False
                bars_in_pos = 0

        # Procesar entradas solo si no estamos ya en una posicion
        if not in_long and not in_short:
            if el[i]:
                out_el[i] = True
                in_long = True
                bars_in_pos = 0
            elif es[i]:
                out_es[i] = True
                in_short = True
                bars_in_pos = 0

    entradas_largo = pd.Series(out_el, index=idx)
    salidas_largo = pd.Series(out_xl, index=idx)
    entradas_corto = pd.Series(out_es, index=idx)
    salidas_corto = pd.Series(out_xs, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto