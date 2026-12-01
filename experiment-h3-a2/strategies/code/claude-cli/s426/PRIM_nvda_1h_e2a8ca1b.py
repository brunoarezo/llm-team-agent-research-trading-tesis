import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_ventana": (5, 30, "int"),
    "gap_umbral": (0.0, 0.01, "float"),
    "ma_ventana": (10, 120, "int"),
    "hold_barras": (1, 3, "int"),
}


def _session_day(index):
    return pd.Series(index.date, index=index)


def indicators(df, gap_ventana, gap_umbral, ma_ventana, hold_barras):
    close = df["close"].astype(float)
    open_ = df["open"].astype(float)

    day = _session_day(df.index)
    is_first_bar = day.ne(day.shift(1))
    is_first_bar.iloc[0] = True

    prev_close = close.shift(1)
    overnight_gap = pd.Series(np.nan, index=df.index)
    mask_first = is_first_bar.values
    overnight_gap.loc[mask_first] = np.log(open_.loc[mask_first].values / prev_close.loc[mask_first].values)

    overnight_gap_filled = overnight_gap.ffill()
    gap_sum = overnight_gap_filled.rolling(window=gap_ventana, min_periods=gap_ventana).sum()

    ma = close.rolling(window=ma_ventana, min_periods=ma_ventana).mean()

    out = pd.DataFrame(index=df.index)
    out["overnight_gap"] = overnight_gap
    out["gap_sum"] = gap_sum
    out["ma"] = ma
    out["is_first_bar"] = is_first_bar
    return out


def generate_signals(df, gap_ventana, gap_umbral, ma_ventana, hold_barras):
    close = df["close"].astype(float)
    ind = indicators(df, gap_ventana, gap_umbral, ma_ventana, hold_barras)

    day = _session_day(df.index)
    is_first_bar = ind["is_first_bar"]
    is_last_bar = is_first_bar.shift(-1)
    is_last_bar.iloc[-1] = True
    is_last_bar = is_last_bar.fillna(False).astype(bool)

    gap_sum = ind["gap_sum"]
    ma = ind["ma"]

    cond_gap = gap_sum > gap_umbral
    cond_ma = close > ma

    entry_signal = is_last_bar & cond_gap & cond_ma
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    day_values = day.values
    entry_idx_list = np.where(entry_signal.values)[0]

    for entry_idx in entry_idx_list:
        entry_day = day_values[entry_idx]
        # buscar el inicio de la siguiente sesion (primer bar distinto del dia de entrada)
        next_start = None
        for j in range(entry_idx + 1, n):
            if day_values[j] != entry_day:
                next_start = j
                break
        if next_start is None:
            continue

        entries[entry_idx] = True

        exit_idx = next_start + (hold_barras - 1)
        if exit_idx >= n:
            exit_idx = n - 1
        exits[exit_idx] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits