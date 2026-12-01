import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "k_rng": (1.2, 3.0, "float"),
    "close_pos": (0.4, 0.8, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_atr, k_rng, close_pos, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    bar_range = high - low
    range_ratio = bar_range / atr

    close_position = (close - low) / bar_range.replace(0, np.nan)

    is_bearish = close < open_

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    out["is_bearish"] = is_bearish
    return out


def generate_signals(df, n_atr, k_rng, close_pos, hold_bars):
    ind = indicators(df, n_atr, k_rng, close_pos, hold_bars)

    valid = ind["atr"].notna() & ind["bar_range"].gt(0)

    signal_bar = (
        valid
        & (ind["range_ratio"] > k_rng)
        & ind["is_bearish"]
        & (ind["close_position"] > close_pos)
    )

    # Entrada en la apertura de la barra siguiente a la barra de señal.
    entries = signal_bar.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    signal_high = df["high"].where(signal_bar)
    # Máximo de la barra de señal que originó la posición actualmente abierta,
    # propagado hacia adelante desde la barra de entrada.
    entry_signal_high = signal_high.shift(1).where(entries)
    active_high = entry_signal_high.ffill()

    close = df["close"]
    idx_pos = np.arange(n)
    entry_positions = pd.Series(np.where(entries.values, idx_pos, np.nan), index=df.index)
    last_entry_pos = entry_positions.ffill()

    bars_since_entry = idx_pos - last_entry_pos.values

    in_trade_scope = last_entry_pos.notna()

    take_profit = in_trade_scope & (close > active_high)
    time_stop = in_trade_scope & (bars_since_entry >= hold_bars)

    exit_raw = (take_profit | time_stop) & in_trade_scope

    # Asegurar que la salida no ocurra en la misma barra de entrada
    # (evitar salidas espurias antes de que la posición exista realmente)
    # y que solo se emita una salida por operación (la primera vez que se cumple la condición).
    exits_list = np.zeros(n, dtype=bool)
    open_trade = False
    trade_entry_idx = -1
    trade_high = np.nan
    entries_arr = entries.values
    close_arr = close.values
    high_arr = df["high"].values

    for i in range(n):
        if not open_trade and entries_arr[i]:
            open_trade = True
            trade_entry_idx = i
            trade_high = signal_high.values[i - 1] if i - 1 >= 0 else np.nan
        if open_trade and i > trade_entry_idx:
            bars_held = i - trade_entry_idx
            if (not np.isnan(trade_high) and close_arr[i] > trade_high) or bars_held >= hold_bars:
                exits_list[i] = True
                open_trade = False
                trade_high = np.nan

    exits = pd.Series(exits_list, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits