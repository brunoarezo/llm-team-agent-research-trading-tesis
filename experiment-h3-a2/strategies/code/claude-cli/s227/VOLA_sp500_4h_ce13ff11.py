import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "mult_rango": (1.2, 3.0, "float"),
    "tercio": (0.5, 0.85, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, atr_n, mult_rango, tercio, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    rango_barra = high - low
    retorno_barra = close - df["open"]
    posicion_cierre = (close - low) / rango_barra.replace(0, np.nan)

    rango_extremo = rango_barra > (mult_rango * atr)
    cierre_tercio_superior = posicion_cierre > tercio

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rango_barra"] = rango_barra
    out["umbral_rango"] = mult_rango * atr
    out["retorno_barra"] = retorno_barra
    out["posicion_cierre"] = posicion_cierre
    out["rango_extremo"] = rango_extremo.astype(float)
    out["cierre_tercio_superior"] = cierre_tercio_superior.astype(float)
    return out


def generate_signals(df, atr_n, mult_rango, tercio, hold_bars):
    ind = indicators(df, atr_n, mult_rango, tercio, hold_bars)

    retorno_negativo = ind["retorno_barra"] < 0
    condicion_entrada = (
        (ind["rango_extremo"] > 0)
        & retorno_negativo
        & (ind["cierre_tercio_superior"] > 0)
        & ind["atr"].notna()
        & ind["rango_barra"].notna()
        & (df["high"] > df["low"])
    )

    entries = condicion_entrada.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high = df["high"].values
    entry_idx = np.flatnonzero(entries.values)

    for i in entry_idx:
        objetivo = df["high"].iloc[i]
        limite = min(i + hold_bars, n - 1)
        salida_idx = limite
        for j in range(i + 1, limite + 1):
            if high[j] > objetivo:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True

    return entries, exits