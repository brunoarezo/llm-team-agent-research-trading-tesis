import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_media": (20, 60, "int"),
    "k_desv": (1.0, 3.5, "float"),
    "max_barras": (10, 80, "int"),
}


def indicators(df, n_media, k_desv, max_barras):
    close = df["close"]

    sma = close.rolling(window=n_media, min_periods=n_media).mean()
    std = close.rolling(window=n_media, min_periods=n_media).std(ddof=0)

    lower_band = sma - k_desv * std
    upper_band = sma + k_desv * std

    return pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "lower_band": lower_band,
            "upper_band": upper_band,
        },
        index=df.index,
    )


def generate_signals(df, n_media, k_desv, max_barras):
    ind = indicators(df, n_media, k_desv, max_barras)

    close = df["close"]
    sma = ind["sma"]
    lower_band = ind["lower_band"]

    prev_close = close.shift(1)
    prev_lower_band = lower_band.shift(1)

    # Primer cruce hacia abajo de la banda inferior (no permanencia),
    # usando solo la barra actual (ya cerrada) y la anterior.
    raw_entries = (close < lower_band) & (prev_close >= prev_lower_band)
    raw_entries = raw_entries.fillna(False)

    n = len(df)
    close_arr = close.to_numpy()
    sma_arr = sma.to_numpy()
    entries_arr = raw_entries.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            touched_mean = (not np.isnan(sma_arr[i])) and (close_arr[i] >= sma_arr[i])
            timed_out = bars_since_entry >= max_barras
            if touched_mean or timed_out:
                exits_out[i] = True
                in_position = False
                bars_since_entry = 0
                # no reentrar en la misma barra en la que se sale
                continue

        if (not in_position) and entries_arr[i]:
            entries_out[i] = True
            in_position = True
            bars_since_entry = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits