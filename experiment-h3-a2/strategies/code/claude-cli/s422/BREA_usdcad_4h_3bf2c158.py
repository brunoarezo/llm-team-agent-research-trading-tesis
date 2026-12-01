import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_window": (5, 30, "int"),
    "atr_ref": (20, 200, "int"),
    "compression_ratio": (0.3, 1.2, "float"),
    "donchian_window": (10, 80, "int"),
    "hold_max": (5, 50, "int"),
}


def indicators(df, atr_window, atr_ref, compression_ratio, donchian_window, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_window, min_periods=atr_window).mean()
    atr_median_ref = atr.rolling(window=atr_ref, min_periods=atr_ref).median()
    atr_ratio = atr / atr_median_ref

    # Canales de Donchian sobre CIERRES, excluyendo la barra actual
    # (shift(1) antes del rolling garantiza que solo se usan barras pasadas).
    donchian_high = close.shift(1).rolling(window=donchian_window, min_periods=donchian_window).max()
    donchian_low = close.shift(1).rolling(window=donchian_window, min_periods=donchian_window).min()

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_ratio": atr_ratio,
            "donchian_high": donchian_high,
            "donchian_low": donchian_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_window, atr_ref, compression_ratio, donchian_window, hold_max):
    ind = indicators(df, atr_window, atr_ref, compression_ratio, donchian_window, hold_max)
    close = df["close"]

    # Condiciones causales: régimen comprimido ya materializado en la barra
    # previa, y ruptura confirmada en el cierre de la barra actual.
    atr_ratio_prev = ind["atr_ratio"].shift(1)
    compressed = atr_ratio_prev < compression_ratio
    breakout_up = close > ind["donchian_high"]
    breakout_down = close < ind["donchian_low"]

    raw_entry = (compressed & breakout_up).fillna(False)
    raw_time_exit_trigger = breakout_down.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    raw_entry_arr = raw_entry.to_numpy()
    raw_exit_arr = raw_time_exit_trigger.to_numpy()

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            if raw_exit_arr[i] or bars_since_entry >= hold_max:
                exits[i] = True
                in_position = False
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits