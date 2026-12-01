import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_act": (10, 60, "int"),
    "p_act": (0.70, 0.95, "float"),
    "hold_max": (3, 20, "int"),
    "tr_lookback": (10, 60, "int"),
}


def indicators(df, n_act, p_act, hold_max, tr_lookback):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    # Percentil móvil del volumen de tics (solo información pasada, ventana incluye la barra actual)
    vol_percentile_rank = volume.rolling(n_act, min_periods=n_act).apply(
        lambda x: (x < x[-1]).mean(), raw=True
    )

    is_peak_bar = vol_percentile_rank >= p_act

    bar_range = (high - low).replace(0, np.nan)
    close_position_in_range = (close - low) / bar_range
    closed_lower_third = close_position_in_range <= (1.0 / 3.0)

    peak_confirmed = is_peak_bar & closed_lower_third

    # Volumen de la barra "pico" más reciente (0 barras atrás no cuenta como "actual")
    prev_volume = volume.shift(1)
    prev_peak_confirmed = peak_confirmed.shift(1).fillna(False).astype(bool)
    activity_declining = volume < prev_volume

    tr_median = true_range.rolling(tr_lookback, min_periods=tr_lookback).median()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["vol_percentile_rank"] = vol_percentile_rank
    out["is_peak_bar"] = is_peak_bar.astype(float)
    out["close_position_in_range"] = close_position_in_range
    out["closed_lower_third"] = closed_lower_third.astype(float)
    out["peak_confirmed"] = peak_confirmed.astype(float)
    out["prev_peak_confirmed"] = prev_peak_confirmed.astype(float)
    out["activity_declining"] = activity_declining.astype(float)
    out["tr_median"] = tr_median
    return out


def generate_signals(df, n_act, p_act, hold_max, tr_lookback):
    ind = indicators(df, n_act, p_act, hold_max, tr_lookback)

    prev_peak_confirmed = ind["prev_peak_confirmed"].astype(bool)
    activity_declining = ind["activity_declining"].astype(bool)

    entries = (prev_peak_confirmed & activity_declining).fillna(False)

    true_range = ind["true_range"]
    tr_median = ind["tr_median"]
    range_contraction = (true_range < tr_median).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    contraction_arr = range_contraction.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if contraction_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        if not in_position and entries_arr[i] and not exits_arr[i]:
            in_position = True
            bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits