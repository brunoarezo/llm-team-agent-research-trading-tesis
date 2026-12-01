import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_long": (50, 200, "int"),
    "ma_short": (5, 40, "int"),
    "pullback_n": (2, 15, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ma_long, ma_short, pullback_n, hold_max):
    close = df["close"]
    low = df["low"]

    ma_long_i = int(ma_long)
    ma_short_i = int(ma_short)
    pullback_n_i = int(pullback_n)

    sma_long = close.rolling(ma_long_i, min_periods=ma_long_i).mean()
    sma_short = close.rolling(ma_short_i, min_periods=ma_short_i).mean()
    # Mínimo de las pullback_n barras ANTERIORES, excluyendo la barra actual.
    pullback_low = low.rolling(pullback_n_i, min_periods=pullback_n_i).min().shift(1)

    out = pd.DataFrame(
        {
            "sma_long": sma_long,
            "sma_short": sma_short,
            "pullback_low": pullback_low,
            "dist_to_sma_short": close - sma_short,
            "dist_to_sma_long": close - sma_long,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_long, ma_short, pullback_n, hold_max):
    ind = indicators(df, ma_long, ma_short, pullback_n, hold_max)
    close = df["close"]

    sma_long = ind["sma_long"]
    sma_short = ind["sma_short"]
    pullback_low = ind["pullback_low"]

    regime_up = close > sma_long          # tendencia alcista estructural
    pullback = close < sma_short          # retroceso de corto plazo
    not_freefall = close > pullback_low   # no está rompiendo el mínimo reciente

    raw_entry = (regime_up & pullback & not_freefall).fillna(False)
    # La decisión se toma con la barra ya cerrada; la entrada se ejecuta
    # en la barra siguiente.
    entry_signal = raw_entry.shift(1).fillna(False).to_numpy()

    recovered = (close > sma_short).fillna(False).to_numpy()
    regime_lost = (close < sma_long).fillna(False).to_numpy()

    n = len(df)
    hold_max_i = int(hold_max)

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if recovered[i] or regime_lost[i] or bars_held >= hold_max_i:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_signal[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits