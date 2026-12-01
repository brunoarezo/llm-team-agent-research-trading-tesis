import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h0": (13, 19, "int"),
    "conc_atr": (0.15, 1.1, "float"),
    "pos_max": (0.15, 0.55, "float"),
    "hold": (2, 10, "int"),
}


def indicators(df, h0, conc_atr, pos_max, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr48 = tr.rolling(window=48, min_periods=48).mean().shift(1)

    conc = (close - prev_close) / atr48

    rango = high - low
    pos_en_rango = pd.Series(np.where(rango > 0, (close - low) / rango, np.nan), index=df.index)

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr48"] = atr48
    out["concesion"] = conc
    out["rango"] = rango
    out["pos_en_rango"] = pos_en_rango
    out["hour"] = hour
    return out


def generate_signals(df, h0, conc_atr, pos_max, hold):
    n = len(df)
    ind = indicators(df, h0, conc_atr, pos_max, hold)

    hour = ind["hour"].to_numpy()
    concesion = ind["concesion"].to_numpy()
    rango = ind["rango"].to_numpy()
    pos_en_rango = ind["pos_en_rango"].to_numpy()
    high = df["high"].to_numpy()
    close = df["close"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid_hours = {h0, h0 + 1, h0 + 2}

    in_position = False
    entry_idx = -1
    entry_high = np.nan

    for t in range(n):
        if in_position:
            bars_since = t - entry_idx
            cond_time = bars_since >= hold
            cond_breakout = close[t] > entry_high
            if cond_time or cond_breakout:
                if hour[t] == 0:
                    # diferir la salida a la siguiente barra operable
                    continue
                exits[t] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
            continue

        if hour[t] == 0:
            continue

        if hour[t] not in valid_hours:
            continue

        c = concesion[t]
        if np.isnan(c) or c > -conc_atr:
            continue

        r = rango[t]
        if r <= 0:
            continue

        pr = pos_en_rango[t]
        if np.isnan(pr) or pr > pos_max:
            continue

        entries[t] = True
        in_position = True
        entry_idx = t
        entry_high = high[t]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits