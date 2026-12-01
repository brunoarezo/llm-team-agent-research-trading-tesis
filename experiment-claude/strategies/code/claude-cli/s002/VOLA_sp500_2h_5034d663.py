import pandas as pd
import numpy as np

PARAM_SPACE = {
    "p": (5, 30, "int"),        # periodo para ATR y para el rango de compresión/ruptura
    "L": (30, 120, "int"),      # ventana histórica para evaluar el cuantil de volatilidad
    "q": (0.1, 0.5, "float"),   # cuantil inferior que define "compresión"
    "m": (1.5, 5.0, "float"),   # multiplicador de ATR para el trailing stop
}


def indicators(df, p, L, q, m):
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

    atr = tr.rolling(window=p, min_periods=p).mean()

    # Cuantil inferior de la propia historia reciente del ATR (solo pasado, rolling causal)
    atr_quantile = atr.rolling(window=L, min_periods=L).quantile(q)

    compression = atr <= atr_quantile

    # Rango de las p barras PREVIAS (excluye la barra actual mediante shift(1))
    range_high = high.rolling(window=p, min_periods=p).max().shift(1)
    range_low = low.rolling(window=p, min_periods=p).min().shift(1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_quantile": atr_quantile,
            "compression": compression,
            "range_high": range_high,
            "range_low": range_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, p, L, q, m):
    ind = indicators(df, p, L, q, m)

    close = df["close"].values
    atr = ind["atr"].values
    compression = ind["compression"].values
    range_high = ind["range_high"].values
    range_low = ind["range_low"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    highest_since_entry = np.nan

    for i in range(n):
        c = close[i]

        if in_position:
            if c > highest_since_entry or np.isnan(highest_since_entry):
                highest_since_entry = c

            has_trail = not np.isnan(atr[i]) and not np.isnan(highest_since_entry)
            trailing_stop = highest_since_entry - m * atr[i] if has_trail else np.nan

            cond_break = (not np.isnan(range_low[i])) and c < range_low[i]
            cond_trail = has_trail and c < trailing_stop

            if cond_break or cond_trail:
                exits[i] = True
                in_position = False
                highest_since_entry = np.nan
        else:
            cond_compress = bool(compression[i]) if not np.isnan(compression[i]) else False if isinstance(compression[i], float) else bool(compression[i])
            cond_breakout = (not np.isnan(range_high[i])) and c > range_high[i]

            if compression[i] and cond_breakout:
                entries[i] = True
                in_position = True
                highest_since_entry = c

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits