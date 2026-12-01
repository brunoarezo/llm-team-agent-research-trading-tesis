import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (5, 10, "int"),
    "ancho": (2, 6, "int"),
    "lookback_bars": (4, 14, "int"),
    "k": (0.3, 2.0, "float"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, hora_inicio, ancho, lookback_bars, k, hold_bars):
    close = df["close"]

    # Retorno acumulado del tramo nocturno: desde el cierre de hace
    # (lookback_bars) barras hasta el cierre de la barra actual (ya conocido
    # antes de decidir sobre la barra de entrada, porque se usa en t-1).
    tramo_ret = close.pct_change(periods=lookback_bars)

    # Desviación típica de ese retorno de tramo sobre las últimas 100
    # observaciones, usando solo información pasada.
    tramo_std = tramo_ret.rolling(window=100, min_periods=20).std()

    hour = df.index.hour
    hora_fin = (hora_inicio + ancho) % 24
    if hora_inicio < hora_fin:
        en_ventana = (hour >= hora_inicio) & (hour < hora_fin)
    else:
        # ventana que cruza medianoche
        en_ventana = (hour >= hora_inicio) | (hour < hora_fin)
    en_ventana = pd.Series(en_ventana, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["tramo_ret"] = tramo_ret
    out["tramo_std"] = tramo_std
    out["en_ventana"] = en_ventana.astype(float)
    out["umbral_negativo"] = -k * tramo_std

    return out


def generate_signals(df, hora_inicio, ancho, lookback_bars, k, hold_bars):
    ind = indicators(df, hora_inicio, ancho, lookback_bars, k, hold_bars)

    # El retorno del tramo nocturno debe estar materializado ANTES de la
    # barra de entrada: se usa el valor de la barra previa (t-1), que solo
    # contiene información hasta el cierre de esa barra previa.
    tramo_ret_prev = ind["tramo_ret"].shift(1)
    umbral_prev = ind["umbral_negativo"].shift(1)

    condicion_debilidad = (tramo_ret_prev < 0) & (tramo_ret_prev < umbral_prev)
    en_ventana = ind["en_ventana"] == 1.0

    entries = (condicion_debilidad & en_ventana).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits