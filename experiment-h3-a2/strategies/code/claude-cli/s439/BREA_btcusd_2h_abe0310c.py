import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 150, "int"),
    "patience_bars": (2, 15, "int"),
    "atr_mult": (1.0, 4.0, "float"),
    "atr_len": (10, 60, "int"),
}


def indicators(df, donchian_n, patience_bars, atr_mult, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo de los high de las donchian_n barras PREVIAS (excluye la barra actual)
    donchian_high = high.rolling(donchian_n).max().shift(1)

    # ATR clásico (Wilder-like usando media móvil simple de TR)
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    breakout = close > donchian_high

    out = pd.DataFrame(index=df.index)
    out["donchian_high"] = donchian_high
    out["atr"] = atr
    out["breakout"] = breakout
    return out


def generate_signals(df, donchian_n, patience_bars, atr_mult, atr_len):
    high = df["high"]
    close = df["close"]

    ind = indicators(df, donchian_n, patience_bars, atr_mult, atr_len)
    donchian_high = ind["donchian_high"]
    atr = ind["atr"]
    breakout = ind["breakout"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    high_vals = high.values
    close_vals = close.values
    atr_vals = atr.values
    breakout_vals = breakout.values
    donchian_valid = ~donchian_high.isna().values
    atr_valid_arr = ~np.isnan(atr_vals)

    in_position = False
    max_since_entry = -np.inf
    bars_without_new_high = 0

    for i in range(n):
        if not in_position:
            if donchian_valid[i] and atr_valid_arr[i] and breakout_vals[i]:
                entries[i] = True
                in_position = True
                max_since_entry = high_vals[i]
                bars_without_new_high = 0
        else:
            # Actualizar máximo alcanzado desde la entrada (usando el high de la barra actual)
            if high_vals[i] > max_since_entry:
                max_since_entry = high_vals[i]
                bars_without_new_high = 0
            else:
                bars_without_new_high += 1

            current_atr = atr_vals[i] if atr_valid_arr[i] else 0.0
            trailing_stop = max_since_entry - atr_mult * current_atr

            failure_to_extend = bars_without_new_high >= patience_bars
            stop_hit = close_vals[i] < trailing_stop

            if failure_to_extend or stop_hit:
                exits[i] = True
                in_position = False
                max_since_entry = -np.inf
                bars_without_new_high = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s