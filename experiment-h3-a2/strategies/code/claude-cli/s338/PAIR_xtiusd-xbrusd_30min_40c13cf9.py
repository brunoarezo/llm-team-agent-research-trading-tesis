import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 80, "int"),
    "vol_len": (40, 250, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def _spread_z(df_a, df_b, ma_len, vol_len):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    idx = log_a.index.union(log_b.index)
    log_a = log_a.reindex(idx)
    log_b = log_b.reindex(idx)

    both_present = log_a.notna() & log_b.notna()

    spread = log_a - log_b

    spread_ma = spread.rolling(ma_len, min_periods=ma_len).mean()
    d = spread - spread_ma

    spread_diff = spread.diff()
    sigma_step = spread_diff.rolling(vol_len, min_periods=vol_len).std()
    sigma = sigma_step * np.sqrt(ma_len)

    z = d / sigma
    z = z.where(both_present)

    return spread, spread_ma, d, sigma, z, both_present


def indicators(df_a, df_b, ma_len, vol_len, z_in, z_out, hold_max):
    spread, spread_ma, d, sigma, z, both_present = _spread_z(df_a, df_b, ma_len, vol_len)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["spread_ma"] = spread_ma
    out["d"] = d
    out["sigma"] = sigma
    out["z"] = z
    out["both_present"] = both_present
    return out


def generate_signals(df_a, df_b, ma_len, vol_len, z_in, z_out, hold_max):
    spread, spread_ma, d, sigma, z, both_present = _spread_z(df_a, df_b, ma_len, vol_len)

    valid = z.notna() & both_present

    cheap = valid & (z < -z_in)   # spread barato -> largo el spread
    rich = valid & (z > z_in)     # spread caro -> corto el spread

    near_zero = valid & (z.abs() < z_out)

    entries_long = cheap & (~rich)
    entries_short = rich & (~cheap)

    # garantizar exclusividad estricta (no deberían solaparse, pero por seguridad)
    overlap = entries_long & entries_short
    entries_long = entries_long & (~overlap)
    entries_short = entries_short & (~overlap)

    # Conteo de barras en posición, para forzar salida por hold_max.
    n = len(z)
    bars_in_long = np.zeros(n, dtype=int)
    bars_in_short = np.zeros(n, dtype=int)

    exits_long = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    entries_long_arr = entries_long.to_numpy()
    entries_short_arr = entries_short.to_numpy()
    near_zero_arr = near_zero.to_numpy()
    valid_arr = valid.to_numpy()

    in_long = False
    in_short = False
    count_long = 0
    count_short = 0

    for i in range(n):
        if not valid_arr[i]:
            # sin dato fiable en esta barra: no se abre ni se fuerza cierre por tiempo,
            # pero si ya hay posición abierta se mantiene el conteo pausado.
            if in_long:
                bars_in_long[i] = count_long
            if in_short:
                bars_in_short[i] = count_long if False else count_short
            continue

        if in_long:
            count_long += 1
            bars_in_long[i] = count_long
            if near_zero_arr[i] or count_long >= hold_max:
                exits_long[i] = True
                in_long = False
                count_long = 0

        if in_short:
            count_short += 1
            bars_in_short[i] = count_short
            if near_zero_arr[i] or count_short >= hold_max:
                exits_short[i] = True
                in_short = False
                count_short = 0

        if (not in_long) and (not in_short):
            if entries_long_arr[i]:
                in_long = True
                count_long = 0
            elif entries_short_arr[i]:
                in_short = True
                count_short = 0

    exits_long = pd.Series(exits_long, index=z.index)
    exits_short = pd.Series(exits_short, index=z.index)

    # las entradas solo son válidas si no coinciden con una salida en la misma barra
    entries_long = entries_long & (~exits_long) & (~exits_short)
    entries_short = entries_short & (~exits_long) & (~exits_short)

    return entries_long, exits_long, entries_short, exits_short