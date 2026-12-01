import pandas as pd
import numpy as np

PARAM_SPACE = {
    "channel_bars": (20, 150, "int"),
    "atr_bars": (10, 70, "int"),
    "max_vol_pct": (0.003, 0.015, "float"),
    "exit_bars": (5, 50, "int"),
    "hold_max": (40, 220, "int"),
}


def indicators(df, channel_bars, atr_bars, max_vol_pct, exit_bars, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal de Donchian de cierres: techo de entrada, excluyendo la barra actual
    upper_channel = close.shift(1).rolling(channel_bars).max()

    # Canal inverso de salida (ventana más corta), excluyendo la barra actual
    lower_channel_exit = close.shift(1).rolling(exit_bars).min()

    # ATR clásico (Wilder simplificado via rolling mean del true range)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_bars).mean()
    atr_pct = atr / close

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["lower_channel_exit"] = lower_channel_exit
    out["atr_pct"] = atr_pct
    out["max_vol_pct"] = max_vol_pct
    return out


def generate_signals(df, channel_bars, atr_bars, max_vol_pct, exit_bars, hold_max):
    close = df["close"]
    ind = indicators(df, channel_bars, atr_bars, max_vol_pct, exit_bars, hold_max)

    upper_channel = ind["upper_channel"]
    lower_channel_exit = ind["lower_channel_exit"]
    atr_pct = ind["atr_pct"]

    breakout = close >= upper_channel
    vol_ok = atr_pct <= max_vol_pct
    entries = (breakout & vol_ok).fillna(False)

    breakdown = close < lower_channel_exit
    exit_signal = breakdown.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()

    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                final_entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_arr[i] or bars_held >= hold_max:
                final_exits[i] = True
                in_position = False
                bars_held = 0

    entries_out = pd.Series(final_entries, index=df.index)
    exits_out = pd.Series(final_exits, index=df.index)
    return entries_out, exits_out