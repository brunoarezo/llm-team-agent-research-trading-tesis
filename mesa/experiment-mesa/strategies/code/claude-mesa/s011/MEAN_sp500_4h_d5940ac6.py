import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_band": (15, 40, "int"),
    "k_sigma": (1.0, 2.25, "float"),
    "w_trend": (60, 200, "int"),
    "hold_max": (3, 10, "int"),
}


def indicators(df, w_band, k_sigma, w_trend, hold_max):
    close = df["close"]

    band_mean = close.shift(1).rolling(window=w_band, min_periods=w_band).mean()
    band_std = close.shift(1).rolling(window=w_band, min_periods=w_band).std()
    trend_mean = close.shift(1).rolling(window=w_trend, min_periods=w_trend).mean()

    lower_band = band_mean - k_sigma * band_std
    distance_to_band = close - lower_band
    distance_to_trend = close - trend_mean

    out = pd.DataFrame(
        {
            "band_mean": band_mean,
            "band_std": band_std,
            "lower_band": lower_band,
            "trend_mean": trend_mean,
            "distance_to_band": distance_to_band,
            "distance_to_trend": distance_to_trend,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_band, k_sigma, w_trend, hold_max):
    close = df["close"]
    ind = indicators(df, w_band, k_sigma, w_trend, hold_max)

    band_mean = ind["band_mean"]
    lower_band = ind["lower_band"]
    trend_mean = ind["trend_mean"]

    is_midnight = df.index.hour == 0

    raw_entry_cond = (close < lower_band) & (close > trend_mean)
    valid_data = band_mean.notna() & trend_mean.notna()
    raw_entry = raw_entry_cond & valid_data & (~is_midnight)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if is_midnight[i]:
            # no se abre ni se cierra en la barra de 00:00
            continue

        if in_position:
            bars_held = i - entry_idx
            close_i = close.iloc[i]
            mean_i = band_mean.iloc[i]
            trend_i = trend_mean.iloc[i]

            exit_signal = False
            if pd.notna(mean_i) and close_i >= mean_i:
                exit_signal = True
            elif bars_held >= hold_max:
                exit_signal = True
            elif pd.notna(trend_i) and close_i < trend_i:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                continue
        else:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i

    return entries, exits