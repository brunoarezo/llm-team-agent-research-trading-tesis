import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rapido": (5, 30, "int"),      # SMA rápida: referencia del retroceso
    "n_lento": (50, 300, "int"),     # SMA lenta: filtro de tendencia estructural larga
    "hold_max": (5, 60, "int"),      # barras máximas en posición si el retroceso no se resuelve
    "sl_pct": (0.02, 0.15, "float"), # stop de protección desde el precio de entrada
}


def indicators(df, n_rapido, n_lento, hold_max, sl_pct):
    close = df["close"]

    sma_rapida = close.rolling(n_rapido).mean()
    sma_lenta = close.rolling(n_lento).mean()
    min_rapido = close.rolling(n_rapido).min()

    dist_lenta = close - sma_lenta
    dist_rapida = close - sma_rapida

    return pd.DataFrame(
        {
            "sma_rapida": sma_rapida,
            "sma_lenta": sma_lenta,
            "min_rapido": min_rapido,
            "dist_lenta": dist_lenta,
            "dist_rapida": dist_rapida,
        },
        index=df.index,
    )


def generate_signals(df, n_rapido, n_lento, hold_max, sl_pct):
    close = df["close"]

    sma_rapida = close.rolling(n_rapido).mean()
    sma_lenta = close.rolling(n_lento).mean()
    min_rapido = close.rolling(n_rapido).min()

    tendencia_alcista = close > sma_lenta
    debajo_rapida_hoy = close < sma_rapida
    encima_rapida_ayer = close.shift(1) > sma_rapida.shift(1)
    estructura_intacta = close > min_rapido

    entradas = (
        tendencia_alcista
        & debajo_rapida_hoy
        & encima_rapida_ayer
        & estructura_intacta
    ).fillna(False)

    resuelto = (close > sma_rapida).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    resuelto_vals = resuelto.values
    entradas_vals = entradas.values

    in_position = False
    entry_price = 0.0
    entry_idx = 0

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_sl = close_vals[i] < entry_price * (1.0 - sl_pct)
            timeout = bars_held >= hold_max
            if hit_sl or resuelto_vals[i] or timeout:
                exits.iloc[i] = True
                in_position = False
        else:
            if entradas_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                entry_idx = i

    return entradas, exits