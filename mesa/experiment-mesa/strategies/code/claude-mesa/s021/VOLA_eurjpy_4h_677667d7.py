import pandas as pd
import numpy as np

PARAM_SPACE = {
    "qr": (0.75, 0.95, "float"),
    "cl": (0.2, 0.55, "float"),
    "H": (2, 15, "int"),
}


def indicators(df, qr, cl, H):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # tr[t] = max(high[t], close[t-1]) - min(low[t], close[t-1])
    upper = pd.concat([high, prev_close], axis=1).max(axis=1)
    lower = pd.concat([low, prev_close], axis=1).min(axis=1)
    tr = upper - lower

    # Qr[t] = cuantil qr de tr sobre las 250 barras PREVIAS a t (no incluye t)
    Qr = tr.shift(1).rolling(250, min_periods=250).quantile(qr)

    rng = (high - low)
    rng_safe = rng.replace(0, np.nan)
    close_pos = (close - low) / rng_safe  # posicion del cierre dentro del rango [0,1]

    out = pd.DataFrame(
        {
            "tr": tr,
            "Qr": Qr,
            "close_pos": close_pos,
            "range": rng,
        },
        index=df.index,
    )
    return out


def generate_signals(df, qr, cl, H):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    n = len(df)

    ind = indicators(df, qr, cl, H)
    tr = ind["tr"]
    Qr = ind["Qr"]
    rng = ind["range"]

    try:
        hours = df.index.hour
    except AttributeError:
        hours = pd.Index([pd.Timestamp(x).hour for x in df.index])
    is_midnight = pd.Series(np.asarray(hours) == 0, index=df.index)

    cond1 = tr >= Qr
    cond2 = close <= (low + cl * (high - low))
    cond3 = close < prev_close
    cond4 = ~is_midnight

    raw_entry = (cond1 & cond2 & cond3 & cond4).fillna(False).to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()
    is_mid_arr = is_midnight.to_numpy()

    in_position = False
    entry_high = np.nan
    entry_low = np.nan
    entry_idx = -1

    i = 0
    while i < n:
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_high = high_arr[i]
                entry_low = low_arr[i]
                entry_idx = i
        else:
            bars_held = i - entry_idx
            invalid_level = entry_low - 0.5 * (entry_high - entry_low)

            target_hit = close_arr[i] >= entry_high
            time_hit = bars_held >= H
            invalidation_hit = close_arr[i] < invalid_level

            if target_hit or time_hit or invalidation_hit:
                if is_mid_arr[i]:
                    # diferir salida a la siguiente barra operable (cierre)
                    if i + 1 < n:
                        exits[i + 1] = True
                    else:
                        exits[i] = True
                    in_position = False
                    entry_high = np.nan
                    entry_low = np.nan
                    entry_idx = -1
                    i += 1
                    continue
                else:
                    exits[i] = True
                    in_position = False
                    entry_high = np.nan
                    entry_low = np.nan
                    entry_idx = -1
        i += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits