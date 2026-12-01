import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 60, "int"),
    "p_bajo": (0.10, 0.40, "float"),
    "p_alto": (0.55, 0.90, "float"),
    "k_atr": (0.5, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n, p_bajo, p_alto, k_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    roll_max = high.rolling(window=n, min_periods=n).max()
    roll_min = low.rolling(window=n, min_periods=n).min()
    rng = roll_max - roll_min

    pctl = (close - roll_min) / rng.replace(0.0, np.nan)

    sma_n = close.rolling(window=n, min_periods=n).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_n = tr.rolling(window=n, min_periods=n).mean()

    banda_inferior = sma_n - k_atr * atr_n

    out = pd.DataFrame(index=df.index)
    out["pctl"] = pctl
    out["sma_n"] = sma_n
    out["atr_n"] = atr_n
    out["banda_inferior"] = banda_inferior
    out["roll_max"] = roll_max
    out["roll_min"] = roll_min
    return out


def generate_signals(df, n, p_bajo, p_alto, k_atr, hold_max):
    ind = indicators(df, n, p_bajo, p_alto, k_atr, hold_max)

    pctl = ind["pctl"]
    close = df["close"]
    banda_inferior = ind["banda_inferior"]

    cond_entrada = (pctl < p_bajo) & (close > banda_inferior)
    cond_entrada = cond_entrada.fillna(False)

    cond_salida_pctl = (pctl > p_alto).fillna(False)

    n_rows = len(df)
    entries = np.zeros(n_rows, dtype=bool)
    exits = np.zeros(n_rows, dtype=bool)

    cond_entrada_arr = cond_entrada.to_numpy()
    cond_salida_arr = cond_salida_pctl.to_numpy()

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n_rows):
        if en_posicion:
            barras_en_posicion += 1
            if cond_salida_arr[i] or barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if cond_entrada_arr[i]:
                entries[i] = True
                en_posicion = True
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits