import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "N": (6, 20, "int"),
    "u": (0.1, 0.6, "float"),
    "H": (4, 24, "int"),
}


def indicators(df, N, u, H):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    atr_t = atr14.shift(1)

    # suelo de la ventana: minimo de los N minimos anteriores a la barra actual
    s_floor = low.shift(1).rolling(N).min()

    sweep_depth = s_floor - low  # positivo si la barra actual barre por debajo de S
    sweep_threshold = u * atr_t

    deep_sweep = sweep_depth > sweep_threshold
    recovered = close > s_floor

    sma20 = close.rolling(20).mean()
    high_close_N = close.shift(1).rolling(N).max()

    hour = df.index.hour if hasattr(df.index, "hour") else pd.Series(index=df.index, data=-1)
    is_midnight = pd.Series(hour, index=df.index) == 0

    out = pd.DataFrame({
        "atr_t": atr_t,
        "s_floor": s_floor,
        "sweep_depth": sweep_depth,
        "sweep_threshold": sweep_threshold,
        "deep_sweep": deep_sweep.astype(float),
        "recovered": recovered.astype(float),
        "sma20": sma20,
        "high_close_N": high_close_N,
        "is_midnight": is_midnight.astype(float),
    }, index=df.index)
    return out


def generate_signals(df, N, u, H):
    ind = indicators(df, N, u, H)
    close = df["close"]

    is_midnight = ind["is_midnight"] == 1

    raw_entry = (ind["deep_sweep"] == 1) & (ind["recovered"] == 1)
    entries = raw_entry & (~is_midnight)
    entries = entries.fillna(False)

    entries_idx = np.where(entries.values)[0]

    exits = pd.Series(False, index=df.index)

    n = len(df)
    active = False
    entry_pos = -1

    for i in range(n):
        if active:
            bars_since = i - entry_pos
            target_hit = close.iloc[i] > ind["high_close_N"].iloc[i] if not math.isnan(ind["high_close_N"].iloc[i]) else False
            invalidation = close.iloc[i] < ind["sma20"].iloc[i] if not math.isnan(ind["sma20"].iloc[i]) else False
            time_stop = bars_since >= H

            if target_hit or invalidation or time_stop:
                if is_midnight.iloc[i] and i + 1 < n:
                    # trasladar al cierre de la barra siguiente operable
                    exits.iloc[i + 1] = True
                else:
                    exits.iloc[i] = True
                active = False
                entry_pos = -1
                continue

        if (not active) and entries.iloc[i]:
            active = True
            entry_pos = i

    return entries, exits