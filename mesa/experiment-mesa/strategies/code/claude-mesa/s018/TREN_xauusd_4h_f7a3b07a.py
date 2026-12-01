import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "b": (2, 12, "int"),
    "n": (3, 5, "int"),
    "g": (0.2, 1.2, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _block_min(low, b, k):
    # minimo del bloque k (k=0 es el mas reciente): barras [t-(k+1)*b+1 .. t-k*b]
    shifted = low.shift(k * b)
    return shifted.rolling(window=b, min_periods=b).min()


def indicators(df, b, n, g):
    low = df["low"]
    close = df["close"]

    atr50 = _true_range(df).rolling(window=50, min_periods=50).mean()

    block_mins = {}
    for k in range(n):
        block_mins[f"m_{k}"] = _block_min(low, b, k)

    m0 = block_mins["m_0"]
    m_last = block_mins[f"m_{n-1}"]

    # escalera estricta: m_0 > m_1 > ... > m_{n-1}
    ladder_ok = pd.Series(True, index=df.index)
    for k in range(n - 1):
        ladder_ok = ladder_ok & (block_mins[f"m_{k}"] > block_mins[f"m_{k+1}"])
        ladder_ok = ladder_ok & block_mins[f"m_{k}"].notna() & block_mins[f"m_{k+1}"].notna()

    rise = m0 - m_last
    scale = atr50 * math.sqrt(n * b)
    magnitude_ok = rise >= (g * scale)

    entry_cond = ladder_ok & magnitude_ok & atr50.notna() & m0.notna() & m_last.notna()

    # ventana de salida: minimo de las 2b barras CERRADAS anteriores a t (excluye la barra actual)
    exit_window_min = low.shift(1).rolling(window=2 * b, min_periods=2 * b).min()
    exit_break = close < exit_window_min

    out = pd.DataFrame(index=df.index)
    out["atr50"] = atr50
    out["m0"] = m0
    out["m_last"] = m_last
    out["rise"] = rise
    out["scale"] = scale
    out["ladder_ok"] = ladder_ok.astype(float)
    out["magnitude_ok"] = magnitude_ok.astype(float)
    out["entry_cond"] = entry_cond.astype(float)
    out["exit_window_min"] = exit_window_min
    out["exit_break"] = exit_break.astype(float)

    return out


def generate_signals(df, b, n, g):
    ind = indicators(df, b, n, g)

    entry_cond = ind["entry_cond"].astype(bool)
    exit_break = ind["exit_break"].astype(bool)

    is_midnight = df.index.to_series().apply(
        lambda ts: ts.hour == 0 and ts.minute == 0
    )
    is_midnight = is_midnight.reindex(df.index).fillna(False)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    max_hold = 3 * b

    in_position = False
    entry_idx = -1
    entry_cond_arr = entry_cond.to_numpy()
    exit_break_arr = exit_break.to_numpy()
    midnight_arr = is_midnight.to_numpy()

    i = 0
    while i < n_bars:
        if not in_position:
            if entry_cond_arr[i] and not midnight_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            cond_exit_break = exit_break_arr[i]
            cond_time_stop = bars_held >= max_hold

            if (cond_exit_break or cond_time_stop) and not midnight_arr[i]:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
            elif (cond_exit_break or cond_time_stop) and midnight_arr[i]:
                # se posterga la salida a la siguiente barra operable
                j = i + 1
                while j < n_bars and midnight_arr[j]:
                    j += 1
                if j < n_bars:
                    exits.iloc[j] = True
                    in_position = False
                    entry_idx = -1
                    i = j
        i += 1

    return entries, exits