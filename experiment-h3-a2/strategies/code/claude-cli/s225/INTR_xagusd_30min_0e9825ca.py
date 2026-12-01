import pandas as pd
import numpy as np

# IDEA: Patrón de calendario por hora del día en XAGUSD 30min sobre la ventana
# de arranque de Nueva York (apertura del pit/ETF de metales, ~13:00-14:00 UTC).
# Se opera solo la continuación del desplazamiento previo a esa ventana, con
# entrada y salida ancladas a horas fijas (UTC) para que el hold no escape del
# límite horario. Salida anticipada si el precio cae por debajo del mínimo de
# la barra de entrada (stop estructural, no de tamaño de posición).

PARAM_SPACE = {
    "hora_entrada": (10, 16, "int"),   # hora UTC (referencia) de la barra de entrada
    "hora_salida": (17, 23, "int"),    # hora UTC (referencia) de la salida obligatoria, mismo día
    "k_barras": (1, 8, "int"),         # nº de barras 30min cerradas usadas para el retorno previo
    "stop_buffer": (0.0, 0.5, "float"),# colchón % bajo el mínimo de la barra de entrada
}


def indicators(df, hora_entrada, hora_salida, k_barras, stop_buffer):
    idx = df.index
    close = df["close"]
    low = df["low"]

    # Máscaras horarias: barra "en punto" (minuto 0) que coincide con la hora
    # de entrada / salida configurada. Se asume timeframe 30min alineado a :00/:30.
    entry_hour_mask = pd.Series(
        (idx.hour == hora_entrada) & (idx.minute == 0), index=idx
    )
    exit_hour_mask = pd.Series(
        (idx.hour == hora_salida) & (idx.minute == 0), index=idx
    )

    # Retorno acumulado de las k_barras barras 30min inmediatamente anteriores
    # y ya cerradas (excluye el close de la propia barra de entrada): usa
    # close.shift(1) como referencia "última barra cerrada antes de la actual".
    lookback_return = close.shift(1).pct_change(k_barras)

    # Mínimo de la barra de entrada, propagado hacia adelante (sin usar datos
    # futuros: ffill solo replica el último valor conocido hasta la fecha).
    entry_low_raw = low.where(entry_hour_mask)
    entry_low = entry_low_raw.ffill()
    stop_level = entry_low * (1.0 - stop_buffer / 100.0)

    out = pd.DataFrame(
        {
            "lookback_return": lookback_return,
            "entry_hour_mask": entry_hour_mask.astype(float),
            "exit_hour_mask": exit_hour_mask.astype(float),
            "entry_low": entry_low,
            "stop_level": stop_level,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, hora_salida, k_barras, stop_buffer):
    ind = indicators(df, hora_entrada, hora_salida, k_barras, stop_buffer)
    close = df["close"]

    # Entrada larga: solo en la barra de la hora de entrada, si el desplazamiento
    # previo (ya cerrado) fue positivo.
    entries = (ind["entry_hour_mask"] > 0) & (ind["lookback_return"] > 0)
    entries = entries.fillna(False).astype(bool)

    # Salida anticipada: el precio (close) cae por debajo del mínimo de la
    # barra de entrada (con un pequeño colchón configurable).
    stop_exit = close < ind["stop_level"]
    stop_exit = stop_exit.fillna(False)

    # Salida obligatoria: barra de la hora de salida fija (mismo día calendario,
    # garantizado porque hora_salida > hora_entrada dentro de los rangos definidos).
    exits = (ind["exit_hour_mask"] > 0) | stop_exit
    exits = exits.fillna(False).astype(bool)

    return entries, exits