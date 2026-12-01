import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.0, 3.0, "float"),
    "pos_cierre": (0.5, 0.9, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, atr_n, exp_mult, pos_cierre, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)

    # True range de cada barra, usando solo su propio OHLC ya cerrado
    # y el cierre de la barra anterior (sin mirar al futuro).
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    # ATR calculado sobre barras ANTERIORES a la actual: se desplaza
    # una posición para excluir el TR de la propia barra en curso.
    atr_prev = atr.shift(1)

    range_bar = high - low
    range_safe = range_bar.replace(0, np.nan)
    close_pos = (close - low) / range_safe
    close_pos = close_pos.fillna(0.5)

    range_ratio = range_bar / atr_prev.replace(0, np.nan)

    cond_expansion = range_bar > (exp_mult * atr_prev)
    cond_bajista = close < open_
    cond_recuperacion = close_pos > pos_cierre

    raw_entry = (cond_expansion & cond_bajista & cond_recuperacion).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["range"] = range_bar
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["raw_entry"] = raw_entry
    return out


def generate_signals(df, atr_n, exp_mult, pos_cierre, hold_bars):
    ind = indicators(df, atr_n, exp_mult, pos_cierre, hold_bars)

    entries = ind["raw_entry"].astype(bool)
    entries.iloc[:] = entries.values  # asegura Series booleana propia

    n = len(df)
    exits = pd.Series(False, index=df.index)

    high_vals = df["high"].values
    close_vals = df["close"].values
    entry_flags = entries.values

    in_position = False
    entry_idx = -1
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            objetivo_alcanzado = close_vals[i] > high_vals[entry_idx]
            tiempo_cumplido = bars_since_entry >= hold_bars
            if objetivo_alcanzado or tiempo_cumplido:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and entry_flags[i]:
            in_position = True
            entry_idx = i
            bars_since_entry = 0

    return entries, exits