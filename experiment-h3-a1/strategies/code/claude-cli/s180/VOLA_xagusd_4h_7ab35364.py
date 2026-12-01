import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (5, 30, "int"),        # barras previas para la media de rango (ATR simple)
    "rango_mult": (1.2, 3.0, "float"),  # cuánto debe expandirse el rango vs su media
    "rango_pct": (0.1, 0.4, "float"),   # posición máxima del cierre dentro del rango (0=low, 1=high)
    "hold_bars": (2, 20, "int"),        # barras máximas en la posición
}


def indicators(df, rango_n, rango_mult, rango_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    bar_range = high - low
    # media del rango calculada solo con barras previas ya cerradas
    avg_range = bar_range.shift(1).rolling(window=rango_n, min_periods=rango_n).mean()
    range_ratio = bar_range / avg_range

    safe_range = bar_range.replace(0, np.nan)
    close_position = (close - low) / safe_range

    bar_return = close - open_

    volume_prev = volume.shift(1)
    volume_ratio = volume / volume_prev

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["range_ratio"] = range_ratio
    out["close_position"] = close_position
    out["bar_return"] = bar_return
    out["volume_ratio"] = volume_ratio
    return out


def generate_signals(df, rango_n, rango_mult, rango_pct, hold_bars):
    ind = indicators(df, rango_n, rango_mult, rango_pct, hold_bars)

    cond_range_expandido = ind["bar_range"] > (rango_mult * ind["avg_range"])
    cond_cierre_extremo_bajo = ind["close_position"] <= rango_pct
    cond_barra_bajista = ind["bar_return"] < 0
    cond_tics_menores = df["volume"] < df["volume"].shift(1)

    raw_entry = (
        cond_range_expandido
        & cond_cierre_extremo_bajo
        & cond_barra_bajista
        & cond_tics_menores
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    highs = df["high"].values
    entry_signal = raw_entry.values
    n = len(df)

    in_position = False
    bars_in_trade = 0
    entry_bar_high = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if highs[i] > entry_bar_high or bars_in_trade >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                entry_bar_high = np.nan
            continue

        if entry_signal[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            entry_bar_high = highs[i]

    return entries, exits