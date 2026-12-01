import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras": (5, 30, "int"),
    "vol_n": (10, 60, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "rec_frac": (0.3, 0.9, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df, n_barras, vol_n, k_sigma, rec_frac, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    # retorno acumulado de las últimas n_barras barras cerradas (incluye la barra actual, ya cerrada)
    cum_ret = log_ret.rolling(n_barras).sum()

    # desviación estándar de los retornos de igual horizonte sobre vol_n barras
    roll_std = log_ret.rolling(vol_n).std()

    # umbral de caída extrema en la escala propia del activo
    threshold = -k_sigma * roll_std

    # rango de la barra y su promedio sobre vol_n barras previas (sin incluir la barra actual)
    bar_range = high - low
    avg_range = bar_range.rolling(vol_n).mean().shift(1)

    # máximo de las n_barras anteriores a la barra actual (no incluye la barra actual)
    max_before = high.rolling(n_barras).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["cum_ret"] = cum_ret
    out["roll_std"] = roll_std
    out["threshold"] = threshold
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["max_before"] = max_before
    return out


def generate_signals(df, n_barras, vol_n, k_sigma, rec_frac, hold_max):
    ind = indicators(df, n_barras, vol_n, k_sigma, rec_frac, hold_max)

    cum_ret = ind["cum_ret"].to_numpy(copy=True)
    threshold = ind["threshold"].to_numpy(copy=True)
    bar_range = ind["bar_range"].to_numpy(copy=True)
    avg_range = ind["avg_range"].to_numpy(copy=True)
    max_before = ind["max_before"].to_numpy(copy=True)

    low = df["low"].to_numpy(copy=True)
    close = df["close"].to_numpy(copy=True)

    n = len(df)

    valid = (
        ~np.isnan(cum_ret)
        & ~np.isnan(threshold)
        & ~np.isnan(bar_range)
        & ~np.isnan(avg_range)
        & ~np.isnan(max_before)
    )

    raw_entry = valid & (cum_ret < threshold) & (bar_range > avg_range)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    max_before_entry = np.nan
    min_since_entry = np.nan
    hold_count = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                max_before_entry = max_before[i]
                min_since_entry = low[i]
                hold_count = 0
        else:
            hold_count += 1
            if low[i] < min_since_entry:
                min_since_entry = low[i]

            drop = max_before_entry - min_since_entry
            exited = False
            if drop > 0:
                recovered = close[i] - min_since_entry
                if recovered >= rec_frac * drop:
                    exits[i] = True
                    in_position = False
                    exited = True

            if not exited and hold_count >= hold_max:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits