import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "compression_percentile": (10.0, 40.0, "float"),
    "breakout_window": (10, 30, "int"),
    "trail_mult": (1.0, 4.0, "float"),
    "max_bars_in_position": (20, 100, "int"),
}


def indicators(df, atr_period, compression_percentile, breakout_window, trail_mult, max_bars_in_position):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Percentil causal del ATR dentro de una ventana de ~3 meses (750 barras de 2h),
    # fijo porque no altera la lógica de la estrategia, solo el horizonte de referencia.
    compression_lookback = 750
    atr_percentile = (
        atr.rolling(compression_lookback, min_periods=compression_lookback).rank(pct=True) * 100.0
    )

    compression = (atr_percentile <= compression_percentile).astype(float)

    # Máximo de las últimas N barras, EXCLUYENDO la barra actual (shift(1)) para
    # comparar el cierre actual contra el canal previo, sin lookahead.
    channel_high = high.rolling(breakout_window, min_periods=breakout_window).max().shift(1)

    exit_low_window = 10
    low_min = low.rolling(exit_low_window, min_periods=exit_low_window).min().shift(1)

    # Referencia continua (no estateful) del nivel de trailing stop, solo informativa;
    # la lógica real de trailing "desde la entrada" se calcula en generate_signals.
    trail_stop_ref = close - trail_mult * atr

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["compression"] = compression
    out["channel_high"] = channel_high
    out["low_min"] = low_min
    out["trail_stop_ref"] = trail_stop_ref
    return out


def generate_signals(df, atr_period, compression_percentile, breakout_window, trail_mult, max_bars_in_position):
    ind = indicators(df, atr_period, compression_percentile, breakout_window, trail_mult, max_bars_in_position)

    close = df["close"].values
    atr = ind["atr"].values
    compression = ind["compression"].values
    channel_high = ind["channel_high"].values
    low_min = ind["low_min"].values

    raw_entry = (compression >= 0.5) & (close > channel_high)
    raw_entry = np.where(np.isnan(channel_high), False, raw_entry)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0
    highest_since_entry = -np.inf

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if close[i] > highest_since_entry:
                highest_since_entry = close[i]

            cur_atr = atr[i]
            if not np.isnan(cur_atr):
                trail_stop = highest_since_entry - trail_mult * cur_atr
                cond_trail = close[i] < trail_stop
            else:
                cond_trail = False

            cur_low_min = low_min[i]
            cond_low = (close[i] < cur_low_min) if not np.isnan(cur_low_min) else False

            cond_time = bars_in_position >= max_bars_in_position

            if cond_trail or cond_low or cond_time:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
                highest_since_entry = -np.inf
                continue

        if (not in_position) and raw_entry[i]:
            entries_arr[i] = True
            in_position = True
            bars_in_position = 0
            highest_since_entry = close[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits