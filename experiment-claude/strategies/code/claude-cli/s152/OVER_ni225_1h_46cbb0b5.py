import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Prima overnight del Nikkei con filtro de fuerza de cierre americano
# ---------------------------------------------------------------------------
# Tesis: el ni225 de contado no cotiza durante la sesión americana. Cualquier
# movimiento del S&P (o del sentimiento global) entre el cierre japonés y la
# reapertura queda "embalsado" y se libera de golpe en el hueco de apertura.
# Se compra al cierre de la última barra de la sesión (hora_cierre) y se
# vende en la primera barra tras la reapertura (hora_apertura), cobrando la
# prima de riesgo overnight. Se evita entrar cuando la propia sesión que
# termina viene de una caída fuerte (liquidación forzada, hueco que
# probablemente continúa a la baja).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_barras_previas": (2, 12, "int"),      # nº de barras 1h para medir el retorno previo al cierre
    "umbral_caida": (0.005, 0.05, "float"),  # caída fraccional máxima tolerada antes de renunciar a la entrada
    "hora_cierre": (0, 23, "int"),           # hora (según el índice del df) de la última barra de la sesión
    "hora_apertura": (0, 23, "int"),         # hora de la primera barra tras la reapertura
    "hold_bars": (4, 30, "int"),             # nº máximo de barras en posición antes de forzar la salida
}


def indicators(df, n_barras_previas, umbral_caida, hora_cierre, hora_apertura, hold_bars):
    """Valores continuos/intermedios usados para construir las señales."""
    close = df["close"]

    # Retorno acumulado de las últimas n_barras_previas barras ya cerradas
    # (solo usa información pasada: shift positivo, sin center ni bfill).
    retorno_previo = close / close.shift(n_barras_previas) - 1.0

    hour = pd.Series(df.index.hour, index=df.index)

    es_hora_cierre = (hour == hora_cierre)
    es_hora_apertura = (hour == hora_apertura)

    # Filtro de fuerza: True si la caída previa NO es peor que el umbral.
    supera_filtro_fuerza = retorno_previo >= -umbral_caida

    out = pd.DataFrame(
        {
            "retorno_previo": retorno_previo,
            "umbral_caida_neg": pd.Series(-umbral_caida, index=df.index),
            "hour": hour.astype(float),
            "es_hora_cierre": es_hora_cierre.astype(float),
            "es_hora_apertura": es_hora_apertura.astype(float),
            "supera_filtro_fuerza": supera_filtro_fuerza.astype(float),
            "hold_bars_param": pd.Series(float(hold_bars), index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_barras_previas, umbral_caida, hora_cierre, hora_apertura, hold_bars):
    """Devuelve (entradas, salidas) como Series booleanas alineadas con df."""
    ind = indicators(df, n_barras_previas, umbral_caida, hora_cierre, hora_apertura, hold_bars)

    hour_arr = ind["hour"].to_numpy()
    entry_condition_arr = (
        (ind["es_hora_cierre"].to_numpy() == 1.0)
        & (ind["supera_filtro_fuerza"].to_numpy() == 1.0)
    )
    open_hour = hora_apertura

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entry_condition_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_held = i - entry_idx
            if hour_arr[i] == open_hour or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits