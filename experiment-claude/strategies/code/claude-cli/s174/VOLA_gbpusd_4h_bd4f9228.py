import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_rango": (1.0, 3.0, "float"),
    "n_banda": (10, 60, "int"),
    "desv_k": (0.5, 2.5, "float"),
    "n_largo": (50, 300, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, k_rango, n_banda, desv_k, n_largo, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low
    rango_mean50 = rango.rolling(50, min_periods=50).mean()

    band_mean = close.rolling(n_banda, min_periods=n_banda).mean()
    band_std = close.rolling(n_banda, min_periods=n_banda).std()
    banda_inferior = band_mean - desv_k * band_std

    trend_mean = close.rolling(n_largo, min_periods=n_largo).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    rango_safe = rango.replace(0, np.nan)
    close_pos = (close - low) / rango_safe

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["rango_mean50"] = rango_mean50
    out["close_pos"] = close_pos
    out["band_mean"] = band_mean
    out["band_std"] = band_std
    out["banda_inferior"] = banda_inferior
    out["trend_mean"] = trend_mean
    out["atr14"] = atr14
    return out


def generate_signals(df, k_rango, n_banda, desv_k, n_largo, hold_max):
    ind = indicators(df, k_rango, n_banda, desv_k, n_largo, hold_max)

    close = df["close"]
    low = df["low"]

    cond_a = ind["rango"] > k_rango * ind["rango_mean50"]
    cond_b = ind["close_pos"] <= 0.20
    cond_c = close < ind["banda_inferior"]
    cond_d = close > ind["trend_mean"]

    raw_signal = (cond_a & cond_b & cond_c & cond_d).fillna(False).to_numpy()

    n = len(df)
    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    atr_vals = ind["atr14"].to_numpy()
    band_mean_vals = ind["band_mean"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            stop_hit = close_vals[i] < stop_level
            band_mean_i = band_mean_vals[i]
            reverted = (not np.isnan(band_mean_i)) and (close_vals[i] > band_mean_i)
            time_hit = bars_held >= hold_max

            if stop_hit or reverted or time_hit:
                exits[i] = True
                in_position = False
                entry_i = -1
                stop_level = -np.inf
        else:
            atr_i = atr_vals[i]
            if raw_signal[i] and not np.isnan(atr_i):
                entries[i] = True
                in_position = True
                entry_i = i
                stop_level = low_vals[i] - 0.5 * atr_i

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits