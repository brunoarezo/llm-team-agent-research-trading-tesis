import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_vol": (30, 300, "int"),
    "pct_vol": (0.80, 0.98, "float"),
    "mult_rango": (1.0, 3.0, "float"),
    "tercio": (0.15, 0.50, "float"),
    "hold_bars": (5, 50, "int"),
}


def _rank_last(x):
    # Percentil (0-1) del último valor de la ventana respecto al resto de
    # la propia ventana. Solo usa datos ya conocidos hasta la barra actual.
    last = x[-1]
    return (x <= last).sum() / len(x)


def indicators(df, ventana_vol, pct_vol, mult_rango, tercio, hold_bars):
    eps = 1e-9
    atr_period = 14

    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Percentil del volumen de tics dentro de su propia ventana reciente.
    vol_percentile = volume.rolling(
        window=int(ventana_vol), min_periods=int(ventana_vol)
    ).apply(_rank_last, raw=True)

    # Rango de la barra y posición del cierre dentro de ese rango.
    bar_range = high - low
    close_pos = (close - low) / (bar_range + eps)

    # ATR de 14 barras (True Range causal, usa el cierre previo).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    range_atr_ratio = bar_range / (atr + eps)

    out = pd.DataFrame(
        {
            "vol_percentile": vol_percentile,
            "bar_range": bar_range,
            "close_pos": close_pos,
            "atr": atr,
            "range_atr_ratio": range_atr_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana_vol, pct_vol, mult_rango, tercio, hold_bars):
    ind = indicators(df, ventana_vol, pct_vol, mult_rango, tercio, hold_bars)

    cond_vol = ind["vol_percentile"] > pct_vol
    cond_close_pos = ind["close_pos"] < tercio
    cond_range = ind["range_atr_ratio"] > mult_rango

    entries_raw = (cond_vol & cond_close_pos & cond_range).fillna(False).to_numpy()

    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = np.nan
    entry_low = np.nan
    bars_held = 0
    hold_bars_int = int(hold_bars)

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_target = closes[i] > entry_high
            hit_stop = closes[i] < entry_low
            hit_time = bars_held >= hold_bars_int
            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_high = np.nan
                entry_low = np.nan
                bars_held = 0
        else:
            if entries_raw[i]:
                entries[i] = True
                in_position = True
                entry_high = highs[i]
                entry_low = lows[i]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits