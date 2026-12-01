import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (10, 150, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
    "vol_lookback": (200, 1000, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max, vol_lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - spread_mean) / spread_std

    std_p90 = spread_std.rolling(
        window=vol_lookback, min_periods=vol_lookback
    ).quantile(0.90)
    filtro_libro_ok = spread_std <= std_p90

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["std_p90"] = std_p90
    out["filtro_libro_ok"] = filtro_libro_ok
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max, vol_lookback):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max, vol_lookback)
    z = ind["z"]
    filtro_ok = ind["filtro_libro_ok"]

    idx = ind.index
    n = len(idx)

    long_entries = np.zeros(n, dtype=bool)
    long_exits = np.zeros(n, dtype=bool)
    short_entries = np.zeros(n, dtype=bool)
    short_exits = np.zeros(n, dtype=bool)

    position = 0
    bars_held = 0

    z_vals = z.to_numpy()
    filtro_vals = filtro_ok.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if math.isnan(zi) or (isinstance(fi, float) and math.isnan(fi)):
            continue

        if position == 0:
            if bool(fi) and zi <= -z_entry:
                long_entries[i] = True
                position = 1
                bars_held = 0
            elif bool(fi) and zi >= z_entry:
                short_entries[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            salir = (abs(zi) <= z_exit) or (bars_held >= hold_max)
            if position == 1 and salir:
                long_exits[i] = True
                position = 0
                bars_held = 0
            elif position == -1 and salir:
                short_exits[i] = True
                position = 0
                bars_held = 0

    entradas_largo = pd.Series(long_entries, index=idx)
    salidas_largo = pd.Series(long_exits, index=idx)
    entradas_corto = pd.Series(short_entries, index=idx)
    salidas_corto = pd.Series(short_exits, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto