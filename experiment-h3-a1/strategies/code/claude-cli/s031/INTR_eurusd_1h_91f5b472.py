import pandas as pd
import numpy as np

# Hora (UTC) de apertura de la sesión de Londres. Es un parámetro estructural
# de la idea (define qué barra es "la primera de la sesión europea"), no un
# parámetro de calibración de la tesis, así que se deja fijo.
LONDON_OPEN_HOUR = 8

PARAM_SPACE = {
    "k": (1.0, 3.0, "float"),
    "n": (10, 40, "int"),
    "h_bars": (1, 8, "int"),
    "pos_thresh": (0.5, 0.9, "float"),
}


def indicators(df, k, n, h_bars, pos_thresh):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    is_session_bar = df.index.hour == LONDON_OPEN_HOUR

    rng = (high - low).replace(0.0, np.nan)
    range_position = (close - low) / rng
    range_position = range_position.fillna(0.5)

    is_bullish = (close > open_).astype(int)

    # Volumen de la barra de apertura de sesión, únicamente en esas barras.
    session_volume = volume.where(is_session_bar)

    # Mediana de las n sesiones previas (misma hora del día), excluyendo la
    # barra actual mediante shift(1): usa solo información pasada.
    session_only = session_volume.dropna()
    median_prev_session_only = (
        session_only.rolling(window=n, min_periods=n).median().shift(1)
    )
    median_session_volume = pd.Series(np.nan, index=df.index)
    median_session_volume.loc[median_prev_session_only.index] = (
        median_prev_session_only.values
    )

    volume_ratio = session_volume / median_session_volume

    out = pd.DataFrame(index=df.index)
    out["is_session_bar"] = is_session_bar.astype(int)
    out["range_position"] = range_position
    out["is_bullish"] = is_bullish
    out["session_volume"] = session_volume
    out["median_session_volume"] = median_session_volume
    out["volume_ratio"] = volume_ratio
    return out


def generate_signals(df, k, n, h_bars, pos_thresh):
    ind = indicators(df, k, n, h_bars, pos_thresh)

    raw_entry = (
        (ind["is_session_bar"] == 1)
        & (ind["is_bullish"] == 1)
        & (ind["range_position"] >= pos_thresh)
        & (ind["volume_ratio"] >= k)
    )
    raw_entry = raw_entry.fillna(False)

    n_bars = len(df)
    raw = raw_entry.to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()

    entries_arr = np.zeros(n_bars, dtype=bool)
    exits_arr = np.zeros(n_bars, dtype=bool)

    in_position = False
    stop_low = -np.inf
    bars_held = 0

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            if closes[i] < stop_low:
                exits_arr[i] = True
                in_position = False
            elif bars_held >= h_bars:
                exits_arr[i] = True
                in_position = False

        if not in_position and raw[i]:
            entries_arr[i] = True
            in_position = True
            bars_held = 0
            stop_low = lows[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits