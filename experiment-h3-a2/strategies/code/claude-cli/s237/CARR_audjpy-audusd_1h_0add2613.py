import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (10, 100, "int"),
    "slow_n": (50, 300, "int"),
    "entry_k": (0.5, 3.0, "float"),
    "hold_bars": (3, 15, "int"),
    "asia_hour": (0, 23, "int"),
}


def indicators(df_a, df_b, trend_n, slow_n, entry_k, hold_bars, asia_hour):
    # Ratio sintético audjpy/audusd ~ usdjpy, en log para estabilidad
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])

    trend_ma = log_ratio.rolling(trend_n, min_periods=trend_n).mean()
    trend_std = log_ratio.rolling(trend_n, min_periods=trend_n).std()
    z = (log_ratio - trend_ma) / trend_std

    slow_ma = log_ratio.rolling(slow_n, min_periods=slow_n).mean()
    slow_slope = slow_ma.diff()

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "trend_ma": trend_ma,
            "trend_std": trend_std,
            "z": z,
            "slow_ma": slow_ma,
            "slow_slope": slow_slope,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, trend_n, slow_n, entry_k, hold_bars, asia_hour):
    ind = indicators(df_a, df_b, trend_n, slow_n, entry_k, hold_bars, asia_hour)
    idx = df_a.index
    n = len(idx)

    hour = idx.hour
    is_asia_bar = (hour == asia_hour)

    valid = (
        ind["trend_ma"].notna()
        & ind["trend_std"].notna()
        & ind["slow_slope"].notna()
        & (ind["trend_std"] > 0)
    )

    cheap = (ind["z"] < -entry_k) & (ind["slow_slope"] > 0)
    expensive = (ind["z"] > entry_k) & (ind["slow_slope"] < 0)

    raw_long_entry = (is_asia_bar & cheap & valid).to_numpy()
    raw_short_entry = (is_asia_bar & expensive & valid).to_numpy()

    ratio_vals = ind["log_ratio"].to_numpy()
    trend_ma_vals = ind["trend_ma"].to_numpy()
    valid_vals = valid.to_numpy()

    # Arrays propios, recién creados con np.zeros: siempre son escribibles,
    # a diferencia de arrays derivados de .values/.to_numpy() de Series
    # de pandas (que pueden venir marcadas como solo-lectura).
    entradas_largo_arr = np.zeros(n, dtype=bool)
    salidas_largo_arr = np.zeros(n, dtype=bool)
    entradas_corto_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        if not valid_vals[i]:
            continue

        acted = False

        if position == 1:
            bars_in_trade += 1
            cross_against = ratio_vals[i] > trend_ma_vals[i]
            if bars_in_trade >= hold_bars or cross_against:
                salidas_largo_arr[i] = True
                position = 0
                bars_in_trade = 0
                acted = True
        elif position == -1:
            bars_in_trade += 1
            cross_against = ratio_vals[i] < trend_ma_vals[i]
            if bars_in_trade >= hold_bars or cross_against:
                salidas_corto_arr[i] = True
                position = 0
                bars_in_trade = 0
                acted = True

        if not acted and position == 0:
            if raw_long_entry[i]:
                entradas_largo_arr[i] = True
                position = 1
                bars_in_trade = 0
            elif raw_short_entry[i]:
                entradas_corto_arr[i] = True
                position = -1
                bars_in_trade = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto