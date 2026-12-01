import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_breakout": (15, 45, "int"),
    "p_momentum": (35, 90, "int"),
    "atr_period": (7, 21, "int"),
    "atr_percentile_window": (60, 180, "int"),
    "atr_percentile_thresh": (65.0, 90.0, "float"),
}


def indicators(df, n_breakout, p_momentum, atr_period, atr_percentile_window, atr_percentile_thresh):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    n_exit = max(int(round(n_breakout / 2)), 1)

    # Rolling highs/lows usando SOLO datos hasta la barra anterior (sin lookahead)
    rolling_high_entry = high.rolling(n_breakout).max().shift(1)
    rolling_low_exit = low.rolling(n_exit).min().shift(1)

    # Momentum acumulado de P barras (retorno pasado, sin adelantar información)
    momentum_p = close.pct_change(p_momentum)

    # True Range y ATR (Wilder simplificado con media móvil simple)
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period).mean()

    # Percentil rolling del ATR (calculado con ventana móvil, no con la serie completa)
    atr_percentile = atr.rolling(atr_percentile_window).apply(
        lambda x: (np.sum(x <= x[-1]) / len(x)) * 100.0, raw=True
    )

    out = pd.DataFrame(index=df.index)
    out["rolling_high_entry"] = rolling_high_entry
    out["rolling_low_exit"] = rolling_low_exit
    out["momentum_p"] = momentum_p
    out["atr"] = atr
    out["atr_percentile"] = atr_percentile
    out["atr_percentile_thresh"] = atr_percentile_thresh
    return out


def generate_signals(df, n_breakout, p_momentum, atr_period, atr_percentile_window, atr_percentile_thresh):
    ind = indicators(df, n_breakout, p_momentum, atr_period, atr_percentile_window, atr_percentile_thresh)
    close = df["close"]

    breakout_up = close > ind["rolling_high_entry"]
    momentum_positive = ind["momentum_p"] > 0
    range_calm = ind["atr_percentile"] < atr_percentile_thresh

    entries = breakout_up & momentum_positive & range_calm
    entries = entries.fillna(False)

    breakdown = close < ind["rolling_low_exit"]
    momentum_turned_negative = ind["momentum_p"] < 0

    exits = breakdown | momentum_turned_negative
    exits = exits.fillna(False)

    return entries, exits