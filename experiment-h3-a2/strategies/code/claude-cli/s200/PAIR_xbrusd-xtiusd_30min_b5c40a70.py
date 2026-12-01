import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 0.5, "float"),
    "mult_tics": (1.0, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}

_VENTANA_VOL = 20  # ventana fija para la media de volumen (definida por la idea, no libre)


def _common_frame(df_a, df_b):
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]
    return idx, a, b


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, mult_tics, hold_max):
    idx, a, b = _common_frame(df_a, df_b)

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])
    spread = log_a - log_b

    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    spread_std_safe = spread_std.replace(0.0, np.nan)
    zscore = (spread - spread_mean) / spread_std_safe

    vol_sum = a["volume"] + b["volume"]
    vol_ma = vol_sum.rolling(window=_VENTANA_VOL, min_periods=_VENTANA_VOL).mean()
    vol_ma_safe = vol_ma.replace(0.0, np.nan)
    vol_ratio = vol_sum / vol_ma_safe

    expansion_filter = vol_ratio > mult_tics

    out = pd.DataFrame(
        {
            "log_a": log_a,
            "log_b": log_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
            "vol_sum": vol_sum,
            "vol_ma": vol_ma,
            "vol_ratio": vol_ratio,
            "expansion_filter": expansion_filter,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, mult_tics, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, mult_tics, hold_max)
    idx = ind.index
    n = len(idx)

    zscore = ind["zscore"].to_numpy(copy=True)
    expansion = ind["expansion_filter"].to_numpy(copy=True)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    for i in range(n):
        z = zscore[i]
        exp_ok = bool(expansion[i]) if not np.isnan(expansion[i]) else False
        z_valid = not np.isnan(z)

        if position == 0:
            if z_valid and exp_ok and z < -umbral_z:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif z_valid and exp_ok and z > umbral_z:
                entries_short[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            cross_zero = z_valid and abs(z) < umbral_salida
            time_stop = bars_held >= hold_max
            if position == 1 and (cross_zero or time_stop):
                exits_long[i] = True
                position = 0
                bars_held = 0
            elif position == -1 and (cross_zero or time_stop):
                exits_short[i] = True
                position = 0
                bars_held = 0

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto