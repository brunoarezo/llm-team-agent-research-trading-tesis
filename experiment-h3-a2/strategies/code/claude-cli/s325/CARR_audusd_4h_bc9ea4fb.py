import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_largo": (100, 300, "int"),
    "n_corto": (10, 40, "int"),
    "n_atr": (7, 30, "int"),
    "m": (0.5, 3.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_largo, n_corto, n_atr, m, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_largo = close.rolling(n_largo).mean()
    sma_corto = close.rolling(n_corto).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    banda_inferior = sma_corto - m * atr

    regimen_carry = close > sma_largo
    retroceso = close < banda_inferior

    out = pd.DataFrame(index=df.index)
    out["sma_largo"] = sma_largo
    out["sma_corto"] = sma_corto
    out["atr"] = atr
    out["banda_inferior"] = banda_inferior
    out["regimen_carry"] = regimen_carry.astype(float)
    out["retroceso"] = retroceso.astype(float)
    return out


def generate_signals(df, n_largo, n_corto, n_atr, m, hold_max):
    ind = indicators(df, n_largo, n_corto, n_atr, m, hold_max)
    close = df["close"]

    sma_largo = ind["sma_largo"]
    sma_corto = ind["sma_corto"]
    banda_inferior = ind["banda_inferior"]

    regimen_carry = close > sma_largo
    retroceso = close < banda_inferior

    entries_raw = (regimen_carry & retroceso).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    close_vals = close.values
    sma_corto_vals = sma_corto.values
    sma_largo_vals = sma_largo.values
    entries_raw_vals = entries_raw.values

    valid_start = max(n_largo, n_corto, n_atr)

    for i in range(n):
        if i < valid_start:
            continue

        if in_position:
            bars_since_entry += 1
            c = close_vals[i]
            sc = sma_corto_vals[i]
            sl = sma_largo_vals[i]

            salida_target = (not np.isnan(sc)) and (c > sc)
            salida_hold = bars_since_entry >= hold_max
            salida_regimen = (not np.isnan(sl)) and (c < sl)

            if salida_target or salida_hold or salida_regimen:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
        else:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0

    return entries, exits