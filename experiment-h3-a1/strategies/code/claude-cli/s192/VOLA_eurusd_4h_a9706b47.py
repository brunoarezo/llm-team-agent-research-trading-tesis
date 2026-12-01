import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "mult_atr": (1.0, 3.0, "float"),
    "pos_cierre": (0.10, 0.45, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, n_atr, mult_atr, pos_cierre, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)

    # Rango verdadero (True Range) de la barra ya cerrada.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR de referencia calculado SOLO con barras previas (shift(1)) para que
    # la barra evaluada nunca contamine su propia media de referencia.
    atr_ref = tr.rolling(window=n_atr, min_periods=n_atr).mean().shift(1)

    rango_barra = high - low
    # Posición relativa del cierre dentro del rango de la barra (0 = low, 1 = high).
    pos_cierre_barra = (close - low) / rango_barra.replace(0, np.nan)

    expansion_ratio = tr / atr_ref
    desplazamiento = close - open_

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_ref": atr_ref,
            "expansion_ratio": expansion_ratio,
            "rango_barra": rango_barra,
            "pos_cierre_barra": pos_cierre_barra,
            "desplazamiento": desplazamiento,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, mult_atr, pos_cierre, hold_bars):
    ind = indicators(df, n_atr, mult_atr, pos_cierre, hold_bars)

    high = df["high"]

    rango_expandido = ind["expansion_ratio"] > mult_atr
    cierre_centrado = (ind["pos_cierre_barra"] >= pos_cierre) & (
        ind["pos_cierre_barra"] <= (1.0 - pos_cierre)
    )
    sin_continuacion_bajista = ind["desplazamiento"] < 0

    condicion_entrada = (
        rango_expandido & cierre_centrado & sin_continuacion_bajista
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high_vals = high.values
    cond_vals = condicion_entrada.values

    en_posicion = False
    entry_idx = -1
    entry_high = np.nan

    for t in range(n):
        if not en_posicion:
            if cond_vals[t]:
                entries.iloc[t] = True
                en_posicion = True
                entry_idx = t
                entry_high = high_vals[t]
        else:
            barras_transcurridas = t - entry_idx
            salida_por_ruptura = high_vals[t] > entry_high
            salida_por_tiempo = barras_transcurridas >= hold_bars

            if salida_por_ruptura or salida_por_tiempo:
                exits.iloc[t] = True
                en_posicion = False
                entry_idx = -1
                entry_high = np.nan

    return entries, exits