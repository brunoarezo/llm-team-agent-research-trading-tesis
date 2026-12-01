import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_k": (1.2, 3.0, "float"),
    "atr_n": (10, 40, "int"),
    "min_n": (3, 20, "int"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, rango_k, atr_n, min_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Media del rango verdadero de las atr_n barras PREVIAS (no incluye la barra actual).
    atr_avg = true_range.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    # Mínimo de la baja de las min_n barras previas (no incluye la barra actual).
    prev_low_min = low.shift(1).rolling(window=min_n, min_periods=min_n).min()

    tr_ratio = true_range / atr_avg

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr_avg": atr_avg,
            "tr_ratio": tr_ratio,
            "close_position": close_position,
            "prev_low_min": prev_low_min,
        },
        index=df.index,
    )
    return out


def generate_signals(df, rango_k, atr_n, min_n, hold_max):
    ind = indicators(df, rango_k, atr_n, min_n, hold_max)

    close = df["close"]
    high = df["high"]

    raw_signal = (
        (ind["tr_ratio"] > rango_k)
        & (ind["close_position"] <= (1.0 / 3.0))
        & (close < ind["prev_low_min"])
    )
    raw_signal = raw_signal.fillna(False).to_numpy()

    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    n = len(df)

    entries = pd.Series(False, index=df.index, dtype=bool)
    exits = pd.Series(False, index=df.index, dtype=bool)

    in_position = False
    bars_since_entry = 0
    signal_high_level = 0.0

    hold_max_int = int(hold_max)

    for i in range(n):
        if not in_position:
            if i > 0 and raw_signal[i - 1]:
                # Señal confirmada en la barra i-1 (cerrada); se entra en la apertura de la barra i.
                entries.iloc[i] = True
                in_position = True
                signal_high_level = high_arr[i - 1]
                bars_since_entry = 1
                if close_arr[i] > signal_high_level or bars_since_entry >= hold_max_int:
                    exits.iloc[i] = True
                    in_position = False
        else:
            bars_since_entry += 1
            if close_arr[i] > signal_high_level or bars_since_entry >= hold_max_int:
                exits.iloc[i] = True
                in_position = False

    return entries, exits