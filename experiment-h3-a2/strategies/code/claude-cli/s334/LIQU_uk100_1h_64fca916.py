import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (7, 25, "int"),
    "k_atr": (0.6, 2.0, "float"),
    "range_pos": (0.15, 0.45, "float"),
    "sma_period": (100, 300, "int"),
    "hold_bars": (3, 12, "int"),
}


def indicators(df, atr_period, k_atr, range_pos, sma_period, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(window=atr_period, min_periods=atr_period).mean()

    bar_return = close - open_
    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    sma_long = close.rolling(window=sma_period, min_periods=sma_period).mean()

    capitulation = (
        (bar_return <= -k_atr * atr)
        & (close_pos_in_range <= range_pos)
        & (close > sma_long)
    )

    bar_mid = (high + low) / 2.0
    bar_low = low

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["close_pos_in_range"] = close_pos_in_range
    out["sma_long"] = sma_long
    out["capitulation"] = capitulation.astype(bool)
    out["bar_mid"] = bar_mid
    out["bar_low"] = bar_low

    return out


def generate_signals(df, atr_period, k_atr, range_pos, sma_period, hold_bars):
    ind = indicators(df, atr_period, k_atr, range_pos, sma_period, hold_bars)

    n = len(df)
    capitulation = ind["capitulation"].to_numpy()
    bar_mid = ind["bar_mid"].to_numpy()
    bar_low = ind["bar_low"].to_numpy()
    close = df["close"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Entrada en la apertura de la barra siguiente a una capitulación detectada
    # (barra ya cerrada). Evitamos entradas mientras ya hay una posición abierta.
    in_position = False
    entry_index = -1
    ref_mid = np.nan
    ref_low = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_index
            exit_now = False

            if close[i] >= ref_mid:
                exit_now = True
            elif close[i] < ref_low:
                exit_now = True
            elif bars_held >= hold_bars:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False

        # Señal de entrada: capitulación confirmada en la barra anterior (i-1),
        # se entra en la apertura de la barra actual (i).
        if not in_position and i >= 1 and capitulation[i - 1]:
            entries[i] = True
            in_position = True
            entry_index = i
            ref_mid = bar_mid[i - 1]
            ref_low = bar_low[i - 1]

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits