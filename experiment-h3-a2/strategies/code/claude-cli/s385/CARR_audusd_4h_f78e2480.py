import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (50, 300, "int"),
    "n_retro": (10, 60, "int"),
    "pct_retro": (0.1, 0.4, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_largo, n_retro, pct_retro, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_largo = close.rolling(n_largo).mean()

    roll_high = high.rolling(n_retro).max()
    roll_low = low.rolling(n_retro).min()
    roll_range = roll_high - roll_low

    nivel_retro = roll_low + pct_retro * roll_range

    close_prev1 = close.shift(1)
    close_prev2 = close.shift(2)

    tendencia_alcista = close > sma_largo
    en_retroceso = close < nivel_retro
    reanudacion = close_prev1 > close_prev2

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["nivel_retro"] = nivel_retro
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["en_retroceso"] = en_retroceso.astype(float)
    out["reanudacion"] = reanudacion.astype(float)
    return out


def generate_signals(df, n_largo, n_retro, pct_retro, hold_max):
    close = df["close"]

    ind = indicators(df, n_largo, n_retro, pct_retro, hold_max)

    sma_largo = ind["sma_largo"]
    roll_high = ind["roll_high"]
    nivel_retro = ind["nivel_retro"]

    tendencia_alcista = close > sma_largo
    en_retroceso = close < nivel_retro
    close_prev1 = close.shift(1)
    close_prev2 = close.shift(2)
    reanudacion = close_prev1 > close_prev2

    valid = sma_largo.notna() & roll_high.notna() & nivel_retro.notna()

    entries = tendencia_alcista & en_retroceso & reanudacion & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    techo_retro = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma_largo.to_numpy()
    roll_high_arr = roll_high.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            barras_en_pos = i - entry_idx
            salida = False

            if not np.isnan(close_arr[i]):
                if not np.isnan(techo_retro) and close_arr[i] > techo_retro:
                    salida = True
                if not np.isnan(sma_arr[i]) and close_arr[i] < sma_arr[i]:
                    salida = True

            if barras_en_pos >= hold_max:
                salida = True

            if salida:
                exits_arr[i] = True
                in_position = False
                techo_retro = np.nan
                entry_idx = -1
        else:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                techo_retro = roll_high_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits