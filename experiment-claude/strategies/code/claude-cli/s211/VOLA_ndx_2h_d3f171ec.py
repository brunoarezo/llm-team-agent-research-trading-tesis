import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Estrategia: Prima de liquidez en NDX 2h — compra del agotamiento vendedor
# con actividad de tics extrema y tendencia larga intacta.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "exp_mult": (1.0, 3.0, "float"),   # múltiplo de ATR para exigir rango expandido
    "atr_n": (5, 30, "int"),           # periodo del ATR
    "tick_pct": (0.80, 0.99, "float"), # percentil de actividad de tics exigido
    "sma_n": (50, 300, "int"),         # periodo de la media larga de tendencia
    "hold_bars": (3, 30, "int"),       # barras máximas de permanencia en la posición
}

_TICK_WINDOW = 250  # ventana fija de barras para calcular el percentil de tics


def indicators(df, exp_mult, atr_n, tick_pct, sma_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True Range / ATR (causal: solo usa la barra actual y el cierre anterior)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    bar_range = high - low

    # Media larga de tendencia
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    # Umbral de percentil de actividad de tics (volumen), calculado SOLO con
    # información pasada: se desplaza una barra antes de tomar la ventana de
    # las últimas _TICK_WINDOW barras, así el umbral nunca usa el propio
    # volumen de la barra que se está evaluando.
    vol_threshold = (
        volume.shift(1)
        .rolling(window=_TICK_WINDOW, min_periods=_TICK_WINDOW)
        .quantile(tick_pct)
    )

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["range_over_atr"] = bar_range / atr
    out["sma_long"] = sma
    out["volume"] = volume
    out["vol_threshold"] = vol_threshold
    return out


def generate_signals(df, exp_mult, atr_n, tick_pct, sma_n, hold_bars):
    ind = indicators(df, exp_mult, atr_n, tick_pct, sma_n, hold_bars)

    close = df["close"]
    open_ = df["open"]
    high = df["high"]

    bearish = close < open_
    range_expanded = ind["bar_range"] > (exp_mult * ind["atr"])
    tick_extreme = df["volume"] > ind["vol_threshold"]
    trend_intact = close > ind["sma_long"]

    raw_signal = (bearish & range_expanded & tick_extreme & trend_intact).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_high = None
    bars_since_entry = 0

    close_vals = close.values
    high_vals = high.values
    raw_vals = raw_signal.values

    for i in range(n):
        if not in_position:
            if raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_high = high_vals[i]
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            reversal_confirmed = close_vals[i] > entry_high
            time_stop = bars_since_entry >= hold_bars
            if reversal_confirmed or time_stop:
                exits.iloc[i] = True
                in_position = False
                entry_high = None
                bars_since_entry = 0

    return entries, exits