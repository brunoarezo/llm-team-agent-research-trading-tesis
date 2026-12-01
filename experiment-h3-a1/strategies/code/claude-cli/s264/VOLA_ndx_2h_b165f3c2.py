import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_rango": (1.2, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "pct_cierre": (0.5, 0.9, "float"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, k_rango, atr_n, pct_cierre, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    # Rango verdadero de la barra (usa solo el cierre previo, sin lookahead)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Referencias calculadas SOLO con barras previas (shift(1) excluye la barra actual)
    atr_ref = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)
    low_ref = low.rolling(atr_n, min_periods=atr_n).min().shift(1)

    # Posición del cierre dentro del rango propio de la barra (0=low, 1=high)
    bar_range = high - low
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    expansion_ratio = tr / atr_ref
    capitulacion = (low < low_ref).astype(float)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_ref": atr_ref,
            "low_ref": low_ref,
            "expansion_ratio": expansion_ratio,
            "close_pos": close_pos,
            "capitulacion": capitulacion,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_rango, atr_n, pct_cierre, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, k_rango, atr_n, pct_cierre, hold_bars)

    cond_expansion = ind["true_range"] > (k_rango * ind["atr_ref"])
    cond_capitulacion = low < ind["low_ref"]
    cond_recuperacion = ind["close_pos"] > pct_cierre

    entry_signal = (cond_expansion & cond_capitulacion & cond_recuperacion).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_i = -1
    entry_low_val = np.nan

    close_vals = close.values
    low_vals = low.values
    signal_vals = entry_signal.values

    for i in range(n):
        if in_position:
            if close_vals[i] < entry_low_val:
                exits.iloc[i] = True
                in_position = False
            elif (i - entry_i) >= hold_bars:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and signal_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_i = i
            entry_low_val = low_vals[i]

    return entries, exits