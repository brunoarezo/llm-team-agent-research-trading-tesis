import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_rango": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "pos_cierre": (0.5, 0.9, "float"),
    "hold_bars": (1, 20, "int"),
}


def indicators(df, k_rango, atr_n, pos_cierre, hold_bars):
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    close = df["close"]

    rango = high - low
    # media del rango de las atr_n barras cerradas PREVIAS a la actual
    # (shift(1) evita incluir la propia barra en su referencia)
    avg_rango_prev = rango.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()

    # ratio de expansión: cuánto excede el rango actual a la media previa
    rango_seguro = rango.replace(0, np.nan)
    expansion_ratio = rango / avg_rango_prev

    # posición del cierre dentro del rango de la propia barra (0=low, 1=high)
    close_pos = (close - low) / rango_seguro

    retorno_barra = close - open_

    expansion_ok = (rango > k_rango * avg_rango_prev).fillna(False)
    close_pos_ok = (close_pos >= pos_cierre).fillna(False)
    bajista_ok = (retorno_barra < 0).fillna(False)

    entry_condition = expansion_ok & close_pos_ok & bajista_ok

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["avg_rango_prev"] = avg_rango_prev
    out["expansion_ratio"] = expansion_ratio
    out["close_pos"] = close_pos
    out["retorno_barra"] = retorno_barra
    out["high_barra_senal"] = high.where(entry_condition)
    out["entry_condition"] = entry_condition.astype(int)

    return out


def generate_signals(df, k_rango, atr_n, pos_cierre, hold_bars):
    ind = indicators(df, k_rango, atr_n, pos_cierre, hold_bars)
    entry_condition = ind["entry_condition"].astype(bool).to_numpy()
    high = df["high"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0
    target_high = np.nan

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if high[i] > target_high or bars_in_position >= hold_bars:
                exits[i] = True
                in_position = False
                bars_in_position = 0
                target_high = np.nan

        if (not in_position) and entry_condition[i]:
            entries[i] = True
            in_position = True
            bars_in_position = 0
            target_high = high[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits