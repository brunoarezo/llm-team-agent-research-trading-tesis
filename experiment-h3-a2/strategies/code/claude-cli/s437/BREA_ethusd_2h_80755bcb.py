import pandas as pd
import numpy as np

PARAM_SPACE = {
    "break_bars": (10, 70, "int"),
    "vol_clock_mult": (1.0, 10.0, "float"),
    "atr_len": (5, 60, "int"),
    "fail_buffer_atr": (0.1, 1.5, "float"),
}


def indicators(df, break_bars, vol_clock_mult, atr_len, fail_buffer_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.ewm(alpha=1.0 / atr_len, adjust=False, min_periods=atr_len).mean()

    # Nivel de ruptura: máximo de las break_bars barras previas, excluyendo la actual.
    breakout_level = high.shift(1).rolling(window=break_bars, min_periods=break_bars).max()

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["breakout_level"] = breakout_level
    out["vol_clock_target"] = vol_clock_mult * atr
    out["fail_level"] = breakout_level - fail_buffer_atr * atr
    return out


def generate_signals(df, break_bars, vol_clock_mult, atr_len, fail_buffer_atr):
    ind = indicators(df, break_bars, vol_clock_mult, atr_len, fail_buffer_atr)
    close = df["close"]
    tr = ind["tr"]
    atr = ind["atr"]
    breakout_level = ind["breakout_level"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid_entry_signal = (close > breakout_level) & (atr > 0) & breakout_level.notna() & atr.notna()

    in_position = False
    entry_atr_target = 0.0
    entry_fail_level = 0.0
    cum_tr = 0.0
    pending_entry_signal = False

    close_vals = close.values
    tr_vals = tr.values
    atr_vals = atr.values
    breakout_vals = breakout_level.values
    fail_buf = fail_buffer_atr
    vcm = vol_clock_mult

    for i in range(n):
        if not in_position:
            # Procesar señal de entrada pendiente de la barra anterior (abrir en la apertura de esta barra).
            if pending_entry_signal:
                in_position = True
                entry_atr_target = vcm * atr_vals[i - 1]
                entry_fail_level = breakout_vals[i - 1] - fail_buf * atr_vals[i - 1]
                cum_tr = 0.0
                entries.iloc[i] = True
                pending_entry_signal = False

            if valid_entry_signal.iloc[i] and not in_position:
                pending_entry_signal = True
        else:
            pending_entry_signal = False

        if in_position:
            cum_tr += tr_vals[i]
            vol_clock_done = cum_tr >= entry_atr_target
            fail_done = close_vals[i] < entry_fail_level

            if entries.iloc[i]:
                # No cerrar en la misma barra de apertura.
                continue

            if vol_clock_done or fail_done:
                exits.iloc[i] = True
                in_position = False
                cum_tr = 0.0

    return entries, exits