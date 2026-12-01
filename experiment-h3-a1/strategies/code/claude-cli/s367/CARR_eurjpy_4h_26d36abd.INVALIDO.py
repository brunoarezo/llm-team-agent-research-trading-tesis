import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_fast": (5, 20, "int"),
    "ma_long": (50, 150, "int"),
    "max_dip": (0.005, 0.05, "float"),
    "hold_bars": (5, 60, "int"),
    "stop_frac": (0.02, 0.15, "float"),
}


def indicators(df, ma_fast, ma_long, max_dip, hold_bars, stop_frac):
    close = df["close"]

    sma_long = close.rolling(ma_long, min_periods=ma_long).mean()
    ema_fast = close.ewm(span=ma_fast, adjust=False, min_periods=ma_fast).mean()

    dip_floor = sma_long * (1.0 - max_dip)
    stop_floor = sma_long * (1.0 - stop_frac)

    carry_structure_up = close > sma_long
    shallow_pullback = (close < ema_fast) & (close > dip_floor)
    prev_down = close.shift(1) < close.shift(2)

    out = pd.DataFrame(
        {
            "sma_long": sma_long,
            "ema_fast": ema_fast,
            "dip_floor": dip_floor,
            "stop_floor": stop_floor,
            "carry_structure_up": carry_structure_up.astype(float),
            "shallow_pullback": shallow_pullback.astype(float),
            "prev_down": prev_down.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_fast, ma_long, max_dip, hold_bars, stop_frac):
    close = df["close"]

    sma_long = close.rolling(ma_long, min_periods=ma_long).mean()
    ema_fast = close.ewm(span=ma_fast, adjust=False, min_periods=ma_fast).mean()

    dip_floor = sma_long * (1.0 - max_dip)
    stop_floor = sma_long * (1.0 - stop_frac)

    close_prev1 = close.shift(1)
    close_prev2 = close.shift(2)

    carry_structure_up = close > sma_long
    shallow_pullback = (close < ema_fast) & (close > dip_floor)
    prev_down = close_prev1 < close_prev2

    entries = (carry_structure_up & shallow_pullback & prev_down).fillna(False)

    # Salida por devengo temporal: hold_bars barras después de cada entrada.
    # shift positivo => solo usa información ya conocida (entradas pasadas).
    exits_time = entries.shift(hold_bars).fillna(False).astype(bool)

    # Salida anticipada: la estructura de carry se rompe.
    exits_stop = (close < stop_floor).fillna(False)

    exits = (exits_time | exits_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits