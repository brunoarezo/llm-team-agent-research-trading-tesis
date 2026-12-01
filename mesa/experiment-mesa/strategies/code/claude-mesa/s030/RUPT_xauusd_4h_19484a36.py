import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (8, 20, "int"),
    "u": (0.15, 0.55, "float"),
    "H": (8, 24, "int"),
}


def indicators(df, N, u, H):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()
    atr_prev = atr14.shift(1)

    T_level = close.shift(1).rolling(N, min_periods=N).max()
    push = close - close.shift(1)

    exit_floor = close.shift(1).rolling(N, min_periods=N).min()
    sma20 = close.rolling(20, min_periods=20).mean()

    out = pd.DataFrame(index=df.index)
    out["T_level"] = T_level
    out["push"] = push
    out["atr_prev"] = atr_prev
    out["push_threshold"] = u * atr_prev
    out["exit_floor"] = exit_floor
    out["sma20"] = sma20
    return out


def generate_signals(df, N, u, H):
    close = df["close"]
    idx = df.index

    ind = indicators(df, N, u, H)
    T_level = ind["T_level"]
    push = ind["push"]
    atr_prev = ind["atr_prev"]
    exit_floor = ind["exit_floor"]
    sma20 = ind["sma20"]

    is_midnight = pd.Series(idx.hour == 0, index=idx)

    raw_entry = (
        (close > T_level)
        & (push > u * atr_prev)
        & (~is_midnight)
    )
    raw_entry = raw_entry.fillna(False)

    raw_exit_cond = (
        (close < exit_floor)
        | (close < sma20)
    ).fillna(False)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    entry_pos = -1

    n = len(idx)
    for i in range(n):
        if not in_position:
            if raw_entry.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
        else:
            bars_since_entry = i - entry_pos
            triggered = raw_exit_cond.iloc[i] or (bars_since_entry >= H)
            if triggered:
                if is_midnight.iloc[i]:
                    # posponer al cierre de la barra siguiente operable
                    j = i + 1
                    while j < n and is_midnight.iloc[j]:
                        j += 1
                    if j < n:
                        exits.iloc[j] = True
                        in_position = False
                        entry_pos = -1
                    # si no hay barra siguiente disponible, no se puede cerrar
                    # (se mantiene la posición hasta que exista una barra operable)
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_pos = -1

    return entries, exits