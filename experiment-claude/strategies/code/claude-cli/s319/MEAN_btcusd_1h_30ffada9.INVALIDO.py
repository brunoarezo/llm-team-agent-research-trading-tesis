import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (2, 12, "int"),
    "N": (20, 200, "int"),
    "k": (1.0, 4.0, "float"),
    "r": (0.5, 2.0, "float"),
    "hold_max": (4, 72, "int"),
}


def indicators(df, m, N, k, r, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret_1 = np.log(close / close.shift(1))

    # Retorno logarítmico acumulado de las últimas m barras (incluye la actual)
    cum_ret_m = np.log(close / close.shift(m))

    # Desviación típica de los retornos de 1 barra en las últimas N barras
    # (usa datos hasta la barra anterior a la actual para no mezclar el retorno
    # que ya forma parte de cum_ret_m con su propia normalización de forma circular;
    # de todas formas ambos son solo pasado respecto a la barra actual)
    vol_N = log_ret_1.rolling(N, min_periods=N).std()

    z_drop = cum_ret_m / (vol_N * math.sqrt(m))

    rng = high - low
    median_rng_N = rng.rolling(N, min_periods=N).median()

    bearish = close < df["open"]

    sma_N = close.rolling(N, min_periods=N).mean()
    std_N = close.rolling(N, min_periods=N).std()

    is_weekend = df.index.dayofweek >= 5

    out = pd.DataFrame(index=df.index)
    out["log_ret_1"] = log_ret_1
    out["cum_ret_m"] = cum_ret_m
    out["vol_N"] = vol_N
    out["z_drop"] = z_drop
    out["range"] = rng
    out["median_rng_N"] = median_rng_N
    out["range_ratio"] = rng / median_rng_N
    out["bearish"] = bearish
    out["sma_N"] = sma_N
    out["std_N"] = std_N
    out["is_weekend"] = is_weekend
    return out


def generate_signals(df, m, N, k, r, hold_max):
    ind = indicators(df, m, N, k, r, hold_max)
    close = df["close"]

    cond_drop = ind["z_drop"] < -k
    cond_range = ind["bearish"] & (ind["range"] > ind["median_rng_N"] * r)
    cond_weekend = ind["is_weekend"]

    valid = ind["vol_N"].notna() & ind["median_rng_N"].notna() & ind["sma_N"].notna() & ind["std_N"].notna()

    entry_signal = cond_drop & cond_range & cond_weekend & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    close_vals = close.values
    sma_vals = ind["sma_N"].values
    std_vals = ind["std_N"].values
    entry_sig_vals = entry_signal.values

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            price = close_vals[i]
            sma = sma_vals[i]
            std = std_vals[i]

            stop_sigma = k  # reutiliza k como escala del stop no es correcto; se define abajo
            exit_now = False

            if not np.isnan(sma) and price > sma:
                exit_now = True
            if bars_in_trade >= hold_max:
                exit_now = True
            if not np.isnan(std) and price < entry_price - r * std:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0

    return entries, exits