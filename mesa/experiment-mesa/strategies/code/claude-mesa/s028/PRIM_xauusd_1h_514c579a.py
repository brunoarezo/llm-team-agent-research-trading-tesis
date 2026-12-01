import pandas as pd
import numpy as np

PARAM_SPACE = {
    "c": (0.5, 3.5, "float"),
    "j": (2, 8, "int"),
    "h": (2, 8, "int"),
}


def indicators(df, c, j, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR: media del true range de las 100 barras anteriores (incluye la actual,
    # no usa nada futuro)
    atr = true_range.rolling(window=100, min_periods=100).mean()

    # nivel de referencia j barras atras y concesion cedida hasta la barra actual
    ref_close = close.shift(j)
    concession = ref_close - close
    threshold = c * atr

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["ref_close"] = ref_close
    out["concession"] = concession
    out["threshold"] = threshold
    return out


def generate_signals(df, c, j, h):
    ind = indicators(df, c, j, h)
    close = df["close"]
    n = len(df)

    hour = df.index.hour
    date = df.index.date

    valid = ind["threshold"].notna() & ind["ref_close"].notna()
    # condicion de entrada: a las 16:00 del broker, el precio ya cedio al
    # menos c*ATR frente al nivel de j barras antes (concesion al fijo)
    raw_entry = (hour == 16) & valid & (ind["concession"].to_numpy() >= ind["threshold"].to_numpy())

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    frozen_level = np.nan
    entry_date = None

    close_vals = close.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = close_vals[i] >= frozen_level
            forced_by_time = (date[i] == entry_date) and (hour[i] >= 22)
            forced_by_hold = bars_held >= h

            if recovered or forced_by_time or forced_by_hold:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                frozen_level = np.nan
                entry_date = None
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                frozen_level = ind["ref_close"].iloc[i]
                entry_date = date[i]

    return entries, exits