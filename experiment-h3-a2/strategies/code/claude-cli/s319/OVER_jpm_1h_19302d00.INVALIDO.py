import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_period": (60, 260, "int"),
    "atr_period": (5, 30, "int"),
    "atr_mult": (1.0, 4.0, "float"),
    "bars_per_session": (5, 10, "int"),
    "max_hold_bars": (2, 4, "int"),
}


def indicators(df, sma_period, atr_period, atr_mult, bars_per_session, max_hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(sma_period, min_periods=sma_period).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Posición dentro de la sesión (0 = primera barra de la sesión, bars_per_session-1 = última)
    bar_idx = np.arange(len(df))
    session_pos = bar_idx % bars_per_session
    is_last_bar = pd.Series(session_pos == (bars_per_session - 1), index=df.index)
    is_first_bar = pd.Series(session_pos == 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["true_range"] = tr
    out["atr"] = atr
    out["tr_atr_ratio"] = tr / atr
    out["is_last_bar"] = is_last_bar
    out["is_first_bar"] = is_first_bar
    out["above_sma"] = close > sma
    out["orderly_close"] = tr <= (atr_mult * atr)

    return out


def generate_signals(df, sma_period, atr_period, atr_mult, bars_per_session, max_hold_bars):
    ind = indicators(df, sma_period, atr_period, atr_mult, bars_per_session, max_hold_bars)

    valid = ind["sma"].notna() & ind["atr"].notna()

    entries = (
        ind["is_last_bar"]
        & ind["above_sma"]
        & ind["orderly_close"]
        & valid
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entries_arr = entries.to_numpy()
    is_first_bar_arr = ind["is_first_bar"].to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            # Salir en el cierre de la primera barra de la sesión siguiente
            if is_first_bar_arr[i]:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
            # Salida forzada si excede el máximo de barras en posición
            elif bars_held >= max_hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits