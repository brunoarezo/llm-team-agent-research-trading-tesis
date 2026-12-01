import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tend": (30, 150, "int"),
    "n_look": (5, 30, "int"),
    "n_atr": (5, 30, "int"),
    "k_desv": (1.0, 4.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_tend, n_look, n_atr, k_desv, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tend = close.rolling(n_tend, min_periods=n_tend).mean()

    roll_max_close = close.rolling(n_look, min_periods=n_look).max()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    drawdown = roll_max_close - close
    desv_atr = drawdown / atr.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma_tend"] = sma_tend
    out["roll_max_close"] = roll_max_close
    out["atr"] = atr
    out["drawdown"] = drawdown
    out["desv_atr"] = desv_atr
    return out


def generate_signals(df, n_tend, n_look, n_atr, k_desv, hold_max):
    close = df["close"]
    ind = indicators(df, n_tend, n_look, n_atr, k_desv, hold_max)

    tendencia_alcista = close > ind["sma_tend"]
    caida_profunda = ind["desv_atr"] > k_desv

    entries = (tendencia_alcista & caida_profunda).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    nivel_recuperacion = np.nan

    entries_arr = entries.to_numpy()
    roll_max_arr = ind["roll_max_close"].to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if close_arr[i] >= nivel_recuperacion or barras_en_pos >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
                nivel_recuperacion = np.nan
                continue

        if (not en_posicion) and entries_arr[i]:
            en_posicion = True
            barras_en_pos = 0
            nivel_recuperacion = roll_max_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits