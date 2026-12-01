import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_len": (15, 40, "int"),
    "exit_len": (5, 25, "int"),
    "atr_len": (10, 30, "int"),
    "atr_ref_len": (60, 150, "int"),
    "hold_max": (20, 80, "int"),
}


def indicators(df, entry_len, exit_len, atr_len, atr_ref_len, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    # Canal Donchian superior de entrada, excluyendo la barra actual
    donchian_high_entry = high.shift(1).rolling(entry_len).max()
    # Canal Donchian inferior de salida, excluyendo la barra actual
    donchian_low_exit = low.shift(1).rolling(exit_len).min()

    # True range y sus medias para medir expansion de volatilidad
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_fast = tr.rolling(atr_len).mean()
    atr_ref = tr.rolling(atr_ref_len).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_high_entry"] = donchian_high_entry
    out["donchian_low_exit"] = donchian_low_exit
    out["atr_fast"] = atr_fast
    out["atr_ref"] = atr_ref
    out["vol_expansion"] = atr_fast - atr_ref
    return out


def generate_signals(df, entry_len, exit_len, atr_len, atr_ref_len, hold_max):
    ind = indicators(df, entry_len, exit_len, atr_len, atr_ref_len, hold_max)

    close = df["close"]

    breakout_up = close > ind["donchian_high_entry"]
    expansion = ind["atr_fast"] > ind["atr_ref"]

    entries = (breakout_up & expansion).fillna(False)

    breakdown = close < ind["donchian_low_exit"]
    exits_channel = breakdown.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_channel_arr = exits_channel.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_channel_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits