import pandas as pd
import numpy as np

PARAM_SPACE = {
    "high_lookback": (10, 80, "int"),
    "dd_atr": (0.5, 3.0, "float"),
    "exit_bars": (3, 30, "int"),
    "exit_frac": (0.3, 1.2, "float"),
}


def indicators(df, high_lookback, dd_atr, exit_bars, exit_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(20, min_periods=20).mean()

    rolling_max_close = close.rolling(high_lookback, min_periods=high_lookback).max()
    drawdown = rolling_max_close - close
    drawdown_atr_units = drawdown / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rolling_max_close"] = rolling_max_close
    out["drawdown"] = drawdown
    out["drawdown_atr_units"] = drawdown_atr_units
    return out


def generate_signals(df, high_lookback, dd_atr, exit_bars, exit_frac):
    close = df["close"]
    n = len(df)

    ind = indicators(df, high_lookback, dd_atr, exit_bars, exit_frac)
    rolling_max_close = ind["rolling_max_close"]
    drawdown_atr_units = ind["drawdown_atr_units"]

    # Identificar el índice (posición) en el que se alcanzó el máximo de
    # cierres dentro de la ventana, usando solo información pasada/actual.
    close_vals = close.values
    max_idx = np.full(n, -1, dtype=int)
    window = []
    # Usamos un enfoque O(n * high_lookback) simple y sin look-ahead:
    # para cada barra i, buscamos la posición del máximo dentro de
    # [i-high_lookback+1, i].
    for i in range(n):
        start = max(0, i - high_lookback + 1)
        if i - start + 1 < high_lookback:
            continue
        seg = close_vals[start:i + 1]
        local_max_pos = start + int(np.argmax(seg))
        max_idx[i] = local_max_pos

    bars_since_max = np.full(n, np.nan)
    valid = max_idx >= 0
    idx_arr = np.arange(n)
    bars_since_max[valid] = idx_arr[valid] - max_idx[valid]
    bars_since_max = pd.Series(bars_since_max, index=df.index)

    # El máximo de referencia debe ser "reciente": dentro de la mitad
    # inicial de la ventana de lookback (esto evita depender de cortes de
    # sesión o percentiles, solo de la propia ventana ya parametrizada).
    recent_high = bars_since_max <= (high_lookback / 2.0)

    raw_entry = (drawdown_atr_units > dd_atr) & recent_high & rolling_max_close.notna()
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    ref_max_price = np.nan
    bars_in_pos = 0

    close_vals2 = close.values
    raw_entry_vals = raw_entry.values
    ref_max_vals = rolling_max_close.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        price = close_vals2[i]
        if in_position:
            bars_in_pos += 1
            drop = ref_max_price - entry_price
            target = entry_price + exit_frac * drop if drop > 0 else entry_price
            if price >= target or bars_in_pos >= exit_bars:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                ref_max_price = np.nan
                bars_in_pos = 0
        else:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = price
                ref_max_price = ref_max_vals[i]
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits