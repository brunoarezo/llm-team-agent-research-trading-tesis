import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (5, 60, "int"),
    "pct_cierre": (0.5, 0.95, "float"),
    "hora_cierre": (14, 23, "int"),
    "hora_salida": (2, 11, "int"),
    "max_barras": (8, 40, "int"),
}


def indicators(df, ma_n, pct_cierre, hora_cierre, hora_salida, max_barras):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_close = close.rolling(ma_n, min_periods=ma_n).mean()
    rango = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / rango
    dist_ma = close - ma_close
    hour = pd.Series(df.index.hour, index=df.index, dtype="float64")

    out = pd.DataFrame(
        {
            "ma_close": ma_close,
            "close_position": close_position,
            "dist_ma": dist_ma,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, pct_cierre, hora_cierre, hora_salida, max_barras):
    ind = indicators(df, ma_n, pct_cierre, hora_cierre, hora_salida, max_barras)

    close_vals = df["close"].values
    ma_close = ind["ma_close"].values
    close_position = ind["close_position"].values
    hour = ind["hour"].values

    valid = ~np.isnan(ma_close) & ~np.isnan(close_position)
    raw_entry = (
        (hour == hora_cierre)
        & (close_vals > ma_close)
        & (close_position >= pct_cierre)
        & valid
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if hour[i] == hora_salida or bars_held >= max_barras:
                exits[i] = True
                in_position = False

    if in_position:
        exits[n - 1] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s