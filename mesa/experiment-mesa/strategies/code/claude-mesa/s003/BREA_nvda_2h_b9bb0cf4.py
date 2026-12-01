import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_range": (8, 30, "int"),
    "stop_frac": (0.4, 1.0, "float"),
    "mult_R": (1.0, 2.4, "float"),
    "hold_bars": (8, 35, "int"),
}


def indicators(df, n_range, stop_frac, mult_R, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Techo y suelo del canal de las n_range barras PREVIAS (excluye la barra actual)
    H = high.rolling(n_range).max().shift(1)
    F = low.rolling(n_range).min().shift(1)
    R = H - F

    # Nivel de ruptura vigente en la barra previa, para detectar la primera confirmacion
    H_prev = H.shift(1)

    invalidacion_level = H - stop_frac * R
    objetivo_level = H + mult_R * R

    out = pd.DataFrame(
        {
            "H": H,
            "F": F,
            "R": R,
            "H_prev": H_prev,
            "close": close,
            "invalidacion_level": invalidacion_level,
            "objetivo_level": objetivo_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_range, stop_frac, mult_R, hold_bars):
    close = df["close"]
    ind = indicators(df, n_range, stop_frac, mult_R, hold_bars)

    H = ind["H"]
    R = ind["R"]
    H_prev = ind["H_prev"]

    cruce_actual = close > H
    cruce_previo = close.shift(1) > H_prev

    # Primera confirmacion: rompe ahora, pero no rompia ya en la barra anterior
    entry_signal = cruce_actual & (~cruce_previo.fillna(False)) & H.notna() & R.notna() & (R > 0)
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    H_frozen = np.nan
    R_frozen = np.nan

    close_vals = close.values
    entry_vals = entry_signal.values

    for t in range(n):
        if not in_position:
            if entry_vals[t]:
                entries.iloc[t] = True
                in_position = True
                entry_idx = t
                H_frozen = H.iloc[t]
                R_frozen = R.iloc[t]
        else:
            invalidacion = H_frozen - stop_frac * R_frozen
            objetivo = H_frozen + mult_R * R_frozen
            bars_held = t - entry_idx

            c = close_vals[t]
            if c <= invalidacion:
                exits.iloc[t] = True
                in_position = False
            elif c >= objetivo:
                exits.iloc[t] = True
                in_position = False
            elif bars_held >= hold_bars:
                exits.iloc[t] = True
                in_position = False

    return entries, exits