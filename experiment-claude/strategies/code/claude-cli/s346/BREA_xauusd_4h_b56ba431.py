import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent": (10, 60, "int"),
    "comp_pct": (0.10, 0.45, "float"),
    "don_n": (10, 60, "int"),
    "exit_n": (5, 40, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, vent, comp_pct, don_n, exit_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de las ultimas `vent` barras CERRADAS (excluye la barra actual)
    roll_high = high.rolling(vent).max()
    roll_low = low.rolling(vent).min()
    rango_n = (roll_high - roll_low).shift(1)

    # Percentil ordinal de rango_n dentro de su distribucion de los ultimos 250 valores
    # rank(pct=True) sobre una ventana rolling da el percentil del ultimo valor
    # respecto a los valores previos de la propia ventana (sin informacion futura)
    pct = rango_n.rolling(250, min_periods=50).apply(
        lambda x: (x <= x[-1]).sum() / len(x), raw=True
    )

    # Ruptura de Donchian: maximo de las don_n barras anteriores, excluyendo la actual
    donchian_high = high.rolling(don_n).max().shift(1)

    # Minimo de exit_n barras anteriores para el trailing de salida
    exit_low = low.rolling(exit_n).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["rango_n"] = rango_n
    out["pct"] = pct
    out["donchian_high"] = donchian_high
    out["exit_low"] = exit_low
    return out


def generate_signals(df, vent, comp_pct, don_n, exit_n, hold_max):
    ind = indicators(df, vent, comp_pct, don_n, exit_n, hold_max)
    close = df["close"]

    compresion = ind["pct"] <= comp_pct
    ruptura = close > ind["donchian_high"]

    entries = (compresion & ruptura).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    exit_low_vals = ind["exit_low"].values
    close_vals = close.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held += 1
            cond_trailing = (not np.isnan(exit_low_vals[i])) and close_vals[i] < exit_low_vals[i]
            cond_hold = bars_held >= hold_max
            if cond_trailing or cond_hold:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            bars_held = 0

    return entries, exits