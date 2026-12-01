import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 40, "int"),
    "k_range": (1.2, 3.5, "float"),
    "sma_period": (20, 100, "int"),
    "n_bars": (3, 20, "int"),
}


def indicators(df, atr_period, k_range, sma_period, n_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True range y ATR (rezagado una barra para no usar el propio rango
    # extremo de la barra actual en la medida de volatilidad "normal").
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean().shift(1)

    range_bar = high - low
    range_ratio = range_bar / atr

    # Posición del cierre dentro de su propio rango: 0 = en el low, 1 = en el high.
    close_pos = np.where(range_bar > 0, (close - low) / range_bar, np.nan)
    close_pos = pd.Series(close_pos, index=df.index)

    # Media móvil de contexto, también rezagada una barra para comparar el
    # cierre actual contra el régimen previo, no contra una media que se
    # incluye a sí misma.
    sma = close.rolling(sma_period, min_periods=sma_period).mean().shift(1)

    midpoint = (high + low) / 2.0

    out = pd.DataFrame(
        {
            "atr": atr,
            "range_bar": range_bar,
            "range_ratio": range_ratio,
            "close_pos": close_pos,
            "sma": sma,
            "midpoint": midpoint,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, k_range, sma_period, n_bars):
    ind = indicators(df, atr_period, k_range, sma_period, n_bars)

    close = df["close"]
    open_ = df["open"]

    bearish = close < open_
    extreme_range = ind["range_bar"] > (k_range * ind["atr"])
    lower_third = ind["close_pos"] <= (1.0 / 3.0)
    below_context = close < ind["sma"]

    raw_entries = (
        bearish
        & extreme_range
        & lower_third
        & below_context
        & ind["atr"].notna()
        & ind["sma"].notna()
        & ind["close_pos"].notna()
    )

    midpoint = ind["midpoint"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0
    entry_mid = 0.0

    close_vals = close.values
    mid_vals = midpoint.values
    raw_entries_vals = raw_entries.values

    for i in range(len(df)):
        if in_position:
            bars_since_entry += 1
            if close_vals[i] > entry_mid or bars_since_entry >= n_bars:
                exits.iat[i] = True
                in_position = False
                bars_since_entry = 0

        if (not in_position) and raw_entries_vals[i]:
            entries.iat[i] = True
            in_position = True
            entry_mid = mid_vals[i]
            bars_since_entry = 0

    return entries, exits