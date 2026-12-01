import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 60, "int"),
    "comp_bars": (2, 12, "int"),
    "ratio_comp": (0.3, 0.9, "float"),
    "exp_ratio": (1.2, 3.0, "float"),
    "hold_bars": (4, 48, "int"),
}


def indicators(df, atr_n, comp_bars, ratio_comp, exp_ratio, hold_bars):
    rng = df["high"] - df["low"]
    rango_medio = rng.rolling(atr_n, min_periods=atr_n).mean()

    ratio = rng / rango_medio

    is_contracted = ratio < ratio_comp
    contracted_count = is_contracted.rolling(comp_bars, min_periods=comp_bars).sum()
    contraccion_sostenida = contracted_count >= comp_bars

    deriva = df["close"] - df["close"].shift(comp_bars)

    expansion = rng > (exp_ratio * rango_medio)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rng
    out["rango_medio"] = rango_medio
    out["ratio_rango"] = ratio
    out["contraccion_sostenida"] = contraccion_sostenida.astype(float)
    out["deriva"] = deriva
    out["expansion"] = expansion.astype(float)
    return out


def generate_signals(df, atr_n, comp_bars, ratio_comp, exp_ratio, hold_bars):
    ind = indicators(df, atr_n, comp_bars, ratio_comp, exp_ratio, hold_bars)

    entries = (ind["contraccion_sostenida"] > 0) & (ind["deriva"] >= 0)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    expansion = ind["expansion"].fillna(0).astype(bool).to_numpy()
    entries_arr = entries.to_numpy()

    in_position = False
    bars_in_trade = 0
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if bars_in_trade >= hold_bars or expansion[i]:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits