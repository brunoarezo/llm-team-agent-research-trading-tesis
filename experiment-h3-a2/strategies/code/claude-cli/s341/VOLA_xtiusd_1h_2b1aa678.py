import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "fast_atr": (3, 15, "int"),
    "slow_atr": (15, 45, "int"),
    "squeeze_ratio": (0.3, 1.0, "float"),
    "donchian_len": (5, 40, "int"),
    "trail_atr": (1.0, 4.0, "float"),
}

# Horizonte máximo fijo de la operación (no es un parámetro libre, solo evita
# posiciones eternas; no altera la lógica de entrada/salida basada en precio).
_HOLD_MAX_BARS = 60


def _atr(df, n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, fast_atr, slow_atr, squeeze_ratio, donchian_len, trail_atr):
    atr_fast = _atr(df, fast_atr)
    atr_slow = _atr(df, slow_atr)
    ratio = atr_fast / atr_slow

    # Máximo de cierres de las 'donchian_len' barras anteriores a la barra
    # evaluada (shift(1) excluye la barra actual -> sin lookahead).
    donchian_max_close = df["close"].shift(1).rolling(donchian_len, min_periods=donchian_len).max()

    bar_range = df["high"] - df["low"]

    out = pd.DataFrame(
        {
            "atr_fast": atr_fast,
            "atr_slow": atr_slow,
            "squeeze_ratio_val": ratio,
            "donchian_max_close": donchian_max_close,
            "bar_range": bar_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, fast_atr, slow_atr, squeeze_ratio, donchian_len, trail_atr):
    ind = indicators(df, fast_atr, slow_atr, squeeze_ratio, donchian_len, trail_atr)

    close = df["close"]
    atr_slow = ind["atr_slow"]
    ratio = ind["squeeze_ratio_val"]
    donchian_max_close = ind["donchian_max_close"]
    bar_range = ind["bar_range"]

    # Todo el cálculo de "compresión previa + ruptura" se evalúa sobre la
    # barra previa (shift(1)) respecto a la barra en la que se podría entrar,
    # y el máximo de donchian usado para esa barra previa excluye a su vez
    # a esa misma barra (shift(2) sobre la serie original). Así la decisión
    # de entrada en la barra t solo usa información cerrada hasta t-1.
    compression_prev = ratio.shift(1) < squeeze_ratio
    breakout_prev = close.shift(1) > donchian_max_close.shift(1)
    wide_range_prev = bar_range.shift(1) > (1.0 * atr_slow.shift(1))

    signal_cond = (compression_prev & breakout_prev & wide_range_prev).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_slow_vals = atr_slow.values
    sig_vals = signal_cond.values

    position = False
    entry_price = 0.0
    highest_since_entry = 0.0
    bars_in_trade = 0

    for i in range(n):
        if not position:
            if sig_vals[i]:
                entries.iloc[i] = True
                position = True
                entry_price = close_vals[i]
                highest_since_entry = close_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            if close_vals[i] > highest_since_entry:
                highest_since_entry = close_vals[i]

            atr_s = atr_slow_vals[i]
            if math.isnan(atr_s):
                continue

            trail_stop = highest_since_entry - trail_atr * atr_s
            init_stop = entry_price - trail_atr * atr_s

            if (
                close_vals[i] < trail_stop
                or close_vals[i] < init_stop
                or bars_in_trade >= _HOLD_MAX_BARS
            ):
                exits.iloc[i] = True
                position = False

    return entries, exits