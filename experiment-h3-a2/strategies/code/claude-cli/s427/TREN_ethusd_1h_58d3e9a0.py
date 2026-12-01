import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ema_fast": (5, 60, "int"),
    "ema_slow": (70, 320, "int"),
    "atr_len": (10, 120, "int"),
    "disloc_mult": (0.3, 2.5, "float"),
    "persist_bars": (3, 15, "int"),
}


def indicators(df, ema_fast, ema_slow, atr_len, disloc_mult, persist_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ema_rapida = close.ewm(span=ema_fast, adjust=False).mean()
    ema_lenta = close.ewm(span=ema_slow, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(span=atr_len, adjust=False).mean()

    disloc = (close - ema_lenta) / atr.replace(0, np.nan)

    close_above_fast = (close > ema_rapida).astype(float)
    window = 2 * persist_bars
    persist_count = close_above_fast.rolling(window, min_periods=window).sum()

    out = pd.DataFrame(
        {
            "ema_rapida": ema_rapida,
            "ema_lenta": ema_lenta,
            "atr": atr,
            "disloc": disloc,
            "persist_count": persist_count,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ema_fast, ema_slow, atr_len, disloc_mult, persist_bars):
    ind = indicators(df, ema_fast, ema_slow, atr_len, disloc_mult, persist_bars)

    ema_rapida = ind["ema_rapida"]
    ema_lenta = ind["ema_lenta"]
    atr = ind["atr"]
    disloc = ind["disloc"]
    persist_count = ind["persist_count"]
    close = df["close"]

    trend_up = ema_rapida > ema_lenta
    dislocated = disloc >= disloc_mult
    persistent = persist_count >= persist_bars

    raw_entry = trend_up & dislocated & persistent
    # Usar solo información hasta el cierre de la barra anterior;
    # la entrada se ejecuta en la apertura de la barra siguiente.
    entries = raw_entry.shift(1).fillna(False).astype(bool)

    structure_break = (close < ema_rapida) & (ema_rapida < ema_lenta)

    n = len(df)
    trail_exit = pd.Series(False, index=df.index)

    in_position = False
    running_max_close = -np.inf

    close_vals = close.values
    atr_vals = atr.values
    struct_break_vals = structure_break.values
    entries_vals = entries.values

    exit_signal = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]

            atr_i = atr_vals[i]
            trailing_breached = False
            if not np.isnan(atr_i):
                trailing_breached = close_vals[i] < (
                    running_max_close - disloc_mult * atr_i
                )

            if struct_break_vals[i] or trailing_breached:
                exit_signal[i] = True
                in_position = False
                running_max_close = -np.inf

        if entries_vals[i] and not in_position:
            in_position = True
            running_max_close = close_vals[i]

    exits = pd.Series(exit_signal, index=df.index)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits