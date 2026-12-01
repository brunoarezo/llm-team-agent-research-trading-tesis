import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "mult_rango": (1.2, 4.0, "float"),
    "pct_zona": (0.15, 0.45, "float"),
    "k_obj": (0.5, 3.0, "float"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, atr_n, mult_rango, pct_zona, k_obj, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    rango_barra = high - low
    ratio_rango_atr = rango_barra / atr

    es_bajista = (close < open_).astype(int)

    rango_no_cero = rango_barra.replace(0, np.nan)
    close_pos_en_rango = (close - low) / rango_no_cero

    cond_expansion_bajista = (
        (ratio_rango_atr > mult_rango)
        & (close < open_)
        & (close_pos_en_rango < pct_zona)
    ).astype(int)

    objetivo_desde_barra = close + k_obj * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "rango_barra": rango_barra,
            "ratio_rango_atr": ratio_rango_atr,
            "close_pos_en_rango": close_pos_en_rango,
            "es_bajista": es_bajista,
            "cond_expansion_bajista": cond_expansion_bajista,
            "objetivo_desde_barra": objetivo_desde_barra,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, mult_rango, pct_zona, k_obj, hold_bars):
    ind = indicators(df, atr_n, mult_rango, pct_zona, k_obj, hold_bars)

    close = df["close"]
    atr = ind["atr"]

    # Condición evaluada sobre la barra ya cerrada (sin adelantar información).
    cond_bar = ind["cond_expansion_bajista"].astype(bool)
    # La entrada se ejecuta en la barra SIGUIENTE a la barra de señal.
    entry_signal = cond_bar.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    atr_vals = atr.values
    entry_signal_vals = entry_signal.values

    in_position = False
    entry_bar_idx = -1
    objetivo = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i] and i - 1 >= 0:
                signal_close = close_vals[i - 1]
                signal_atr = atr_vals[i - 1]
                if not np.isnan(signal_close) and not np.isnan(signal_atr):
                    entries.iloc[i] = True
                    in_position = True
                    entry_bar_idx = i
                    objetivo = signal_close + k_obj * signal_atr
        else:
            bars_held = i - entry_bar_idx
            objetivo_alcanzado = close_vals[i] > objetivo
            tiempo_agotado = bars_held >= hold_bars
            if objetivo_alcanzado or tiempo_agotado:
                exits.iloc[i] = True
                in_position = False
                entry_bar_idx = -1
                objetivo = np.nan

    return entries, exits