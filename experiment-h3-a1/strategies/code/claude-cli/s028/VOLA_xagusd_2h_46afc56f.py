import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_dec": (2, 6, "int"),
    "mult_pico": (1.1, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "mult_salida": (1.0, 3.0, "float"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, n_dec, mult_pico, n_atr, mult_salida, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango verdadero (True Range), usando solo la barra actual y el cierre anterior.
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    # Paso decreciente: TR de la barra actual por debajo del de la anterior.
    decreasing_step = (tr.diff() < 0).astype(float)

    # Secuencia de n_dec barras estrictamente decrecientes exige n_dec-1 pasos
    # decrecientes consecutivos terminando en la barra actual.
    window = max(n_dec - 1, 1)
    decreasing_run = decreasing_step.rolling(window, min_periods=window).sum()
    is_decreasing_seq = decreasing_run == window

    # Barra pico: la que precede al inicio de la secuencia decreciente,
    # es decir n_dec barras atrás respecto a la barra actual.
    spike_tr = tr.shift(n_dec)
    spike_atr = atr.shift(n_dec)
    is_spike = spike_tr > (mult_pico * spike_atr)

    entry_condition = (is_decreasing_seq & is_spike).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["decreasing_run"] = decreasing_run
    out["is_decreasing_seq"] = is_decreasing_seq.astype(float)
    out["spike_tr"] = spike_tr
    out["spike_atr"] = spike_atr
    out["is_spike"] = is_spike.astype(float)
    out["entry_condition"] = entry_condition.astype(float)
    return out


def generate_signals(df, n_dec, mult_pico, n_atr, mult_salida, hold_bars):
    ind = indicators(df, n_dec, mult_pico, n_atr, mult_salida, hold_bars)
    entry_condition = ind["entry_condition"].fillna(0.0).astype(bool)
    tr = ind["tr"]
    atr = ind["atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(1, n):
        if not in_position:
            # La condición se evalúa con la barra i-1 ya cerrada;
            # la entrada se ejecuta en la barra siguiente (i).
            if bool(entry_condition.iloc[i - 1]):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                continue
        else:
            bars_held += 1
            tr_i = tr.iloc[i]
            atr_i = atr.iloc[i]
            reexpanded = bool(pd.notna(tr_i) and pd.notna(atr_i) and tr_i > mult_salida * atr_i)
            timed_out = bars_held >= hold_bars
            if reexpanded or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits