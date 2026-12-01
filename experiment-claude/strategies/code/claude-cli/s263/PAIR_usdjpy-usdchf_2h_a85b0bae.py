import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "atr_n": (5, 50, "int"),
    "hold_max": (5, 60, "int"),
}


def _compute(df_a, df_b, ventana, umbral_z, atr_n, hold_max):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    mean_a = a["close"].rolling(ventana, min_periods=ventana).mean()
    std_a = a["close"].rolling(ventana, min_periods=ventana).std()
    z_a = (a["close"] - mean_a) / std_a

    mean_b = b["close"].rolling(ventana, min_periods=ventana).mean()
    std_b = b["close"].rolling(ventana, min_periods=ventana).std()
    z_b = (b["close"] - mean_b) / std_b

    raw_spread = z_a - z_b
    spread_mean = raw_spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = raw_spread.rolling(ventana, min_periods=ventana).std()
    spread_z = (raw_spread - spread_mean) / spread_std

    range_a = a["high"] - a["low"]
    range_b = b["high"] - b["low"]
    atr_a = range_a.rolling(atr_n, min_periods=atr_n).mean()
    atr_b = range_b.rolling(atr_n, min_periods=atr_n).mean()
    median_range_a = range_a.rolling(200, min_periods=200).median()
    median_range_b = range_b.rolling(200, min_periods=200).median()

    vol_filter = (atr_a > median_range_a) & (atr_b > median_range_b)
    data_ready = z_a.notna() & z_b.notna() & spread_z.notna()

    long_condition = ((spread_z < -umbral_z) & vol_filter & data_ready).fillna(False)
    short_condition = ((spread_z > umbral_z) & vol_filter & data_ready).fillna(False)

    n = len(spread_z)
    bars_since_long = np.full(n, np.inf)
    bars_since_short = np.full(n, np.inf)
    cnt_l = np.inf
    cnt_s = np.inf
    long_vals = long_condition.values
    short_vals = short_condition.values
    for i in range(n):
        if long_vals[i]:
            cnt_l = 0
        elif np.isfinite(cnt_l):
            cnt_l += 1
        bars_since_long[i] = cnt_l

        if short_vals[i]:
            cnt_s = 0
        elif np.isfinite(cnt_s):
            cnt_s += 1
        bars_since_short[i] = cnt_s

    bars_since_long = pd.Series(bars_since_long, index=idx)
    bars_since_short = pd.Series(bars_since_short, index=idx)

    zero_cross_up = ((spread_z.shift(1) < 0) & (spread_z >= 0)).fillna(False)
    zero_cross_down = ((spread_z.shift(1) > 0) & (spread_z <= 0)).fillna(False)

    out = pd.DataFrame(index=idx)
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["raw_spread"] = raw_spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["spread_z"] = spread_z
    out["range_a"] = range_a
    out["range_b"] = range_b
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["median_range_a"] = median_range_a
    out["median_range_b"] = median_range_b
    out["vol_filter"] = vol_filter.astype(float)
    out["umbral_largo"] = -umbral_z
    out["umbral_corto"] = umbral_z
    out["long_condition"] = long_condition.astype(float)
    out["short_condition"] = short_condition.astype(float)
    out["bars_since_long"] = bars_since_long
    out["bars_since_short"] = bars_since_short
    out["zero_cross_up"] = zero_cross_up.astype(float)
    out["zero_cross_down"] = zero_cross_down.astype(float)
    out["hold_max_param"] = float(hold_max)

    return out, long_condition, short_condition, zero_cross_up, zero_cross_down, bars_since_long, bars_since_short


def indicators(df_a, df_b, ventana, umbral_z, atr_n, hold_max):
    out, _, _, _, _, _, _ = _compute(df_a, df_b, ventana, umbral_z, atr_n, hold_max)
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, atr_n, hold_max):
    (
        _,
        long_condition,
        short_condition,
        zero_cross_up,
        zero_cross_down,
        bars_since_long,
        bars_since_short,
    ) = _compute(df_a, df_b, ventana, umbral_z, atr_n, hold_max)

    entradas_largo = long_condition
    entradas_corto = short_condition

    salidas_largo = (zero_cross_up | (bars_since_long >= hold_max)).fillna(False)
    salidas_corto = (zero_cross_down | (bars_since_short >= hold_max)).fillna(False)

    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    entradas_largo = entradas_largo.astype(bool)
    salidas_largo = salidas_largo.astype(bool)
    entradas_corto = entradas_corto.astype(bool)
    salidas_corto = salidas_corto.astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto