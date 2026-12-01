import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_banda": (10, 60, "int"),
    "k_banda": (1.0, 3.5, "float"),
    "mult_rango": (1.0, 3.0, "float"),
    "ventana_tendencia": (500, 1000, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ventana_banda, k_banda, mult_rango, ventana_tendencia, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_banda = close.rolling(ventana_banda).mean()
    std_banda = close.rolling(ventana_banda).std()
    banda_inferior = sma_banda - k_banda * std_banda

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(24).mean()

    rango_barra = high - low

    sma_tendencia = close.rolling(ventana_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_banda"] = sma_banda
    out["std_banda"] = std_banda
    out["banda_inferior"] = banda_inferior
    out["atr24"] = atr
    out["rango_barra"] = rango_barra
    out["sma_tendencia"] = sma_tendencia
    return out


def generate_signals(df, ventana_banda, k_banda, mult_rango, ventana_tendencia, hold_max):
    ind = indicators(df, ventana_banda, k_banda, mult_rango, ventana_tendencia, hold_max)
    close = df["close"]

    cond_cierre_bajo_banda = close < ind["banda_inferior"]
    cond_rango_amplio = ind["rango_barra"] >= mult_rango * ind["atr24"]
    cond_tendencia_alcista = close > ind["sma_tendencia"]

    valid = (
        ind["sma_banda"].notna()
        & ind["std_banda"].notna()
        & ind["atr24"].notna()
        & ind["sma_tendencia"].notna()
    )

    entries = cond_cierre_bajo_banda & cond_rango_amplio & cond_tendencia_alcista & valid
    entries = entries.fillna(False)

    cond_normalizacion = close > ind["sma_banda"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    normaliz_arr = cond_normalizacion.fillna(False).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if normaliz_arr[i] or bars_in_trade >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
            continue

        if entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits