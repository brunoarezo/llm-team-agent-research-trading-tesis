import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (11, 20, "int"),
    "hold_bars": (1, 6, "int"),
    "ret_n": (2, 12, "int"),
    "ret_umbral": (0.2, 3.0, "float"),
}


def indicators(df, hora_entrada, hold_bars, ret_n, ret_umbral):
    close = df["close"]

    # Retorno acumulado (%) de las últimas ret_n barras ya cerradas,
    # medido en la barra actual (sin usar información futura).
    ret_acumulado = close.pct_change(periods=ret_n) * 100.0

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_acumulado"] = ret_acumulado
    out["hora"] = hora
    out["es_hora_entrada"] = (hora == hora_entrada).astype(int)
    return out


def generate_signals(df, hora_entrada, hold_bars, ret_n, ret_umbral):
    close = df["close"]
    n = len(df)

    ret_acumulado = close.pct_change(periods=ret_n) * 100.0
    hora = pd.Series(df.index.hour, index=df.index)

    condicion_hora = (hora == hora_entrada)
    condicion_no_liquidacion = ret_acumulado >= -abs(ret_umbral)

    entries = (condicion_hora & condicion_no_liquidacion).fillna(False)
    entries = entries.astype(bool)

    # Salida: hold_bars barras de 1h después de cada entrada.
    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_positions = entry_positions + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    if len(exit_positions) > 0:
        exits.iloc[exit_positions] = True

    return entries, exits