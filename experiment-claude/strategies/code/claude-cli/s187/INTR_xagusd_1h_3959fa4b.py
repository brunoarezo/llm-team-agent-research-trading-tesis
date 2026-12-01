import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_londres": (5, 9, "int"),
    "asia_bars": (3, 10, "int"),
    "umbral_caida": (0.10, 0.60, "float"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, hora_londres, asia_bars, umbral_caida, hold_bars):
    close = df["close"]

    # Retorno acumulado de las 'asia_bars' barras cerradas inmediatamente
    # anteriores a la barra actual: close[t-1] / close[t-1-asia_bars] - 1
    ret_prev = close.shift(1)
    ret_base = close.shift(1 + asia_bars)
    asia_return = ret_prev / ret_base - 1.0

    hora = df.index.hour
    es_hora_londres = pd.Series(hora == hora_londres, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["asia_return"] = asia_return
    out["es_hora_londres"] = es_hora_londres.astype(float)
    out["umbral_caida"] = -umbral_caida / 100.0
    return out


def generate_signals(df, hora_londres, asia_bars, umbral_caida, hold_bars):
    ind = indicators(df, hora_londres, asia_bars, umbral_caida, hold_bars)

    umbral = -umbral_caida / 100.0
    condicion_caida = ind["asia_return"] < umbral
    condicion_hora = ind["es_hora_londres"] > 0.5

    entries = (condicion_hora & condicion_caida).fillna(False)

    # Salida tras 'hold_bars' barras desde cada entrada.
    exit_idx = np.zeros(len(df), dtype=bool)
    entry_positions = np.where(entries.values)[0]
    n = len(df)
    for pos in entry_positions:
        target = pos + hold_bars
        if target < n:
            exit_idx[target] = True

    exits = pd.Series(exit_idx, index=df.index)

    return entries, exits