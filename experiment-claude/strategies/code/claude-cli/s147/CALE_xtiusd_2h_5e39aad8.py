import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),   # hora del servidor que marca el cierre semanal de referencia
    "ma_filtro": (5, 30, "int"),      # periodo de la media simple usada como filtro de tendencia
    "hold_bars": (6, 18, "int"),      # barras de permanencia (12 barras de 2h = 24h ~ miércoles->jueves)
}


def indicators(df, hora_entrada, ma_filtro, hold_bars):
    idx = df.index

    dayofweek = pd.Series(idx.dayofweek, index=idx).astype(float)
    hour = pd.Series(idx.hour, index=idx).astype(float)

    sma = df["close"].rolling(window=ma_filtro, min_periods=ma_filtro).mean()

    is_wednesday = (dayofweek == 2).astype(float)
    reaches_hour = (hour >= hora_entrada).astype(float)

    out = pd.DataFrame(
        {
            "sma": sma,
            "dayofweek": dayofweek,
            "hour": hour,
            "is_wednesday": is_wednesday,
            "reaches_hour": reaches_hour,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, ma_filtro, hold_bars):
    idx = df.index

    dayofweek = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    is_wednesday = dayofweek == 2
    reaches_hour = hour >= hora_entrada

    # Barra que cualifica: es miércoles y ya alcanzó/superó la hora de entrada.
    qualifies = is_wednesday & reaches_hour

    # Solo queremos la PRIMERA barra de cada miércoles que cumple la condición
    # de hora (evita el problema de que hora_entrada no coincida exactamente
    # con la rejilla horaria del broker, lo que hacía que la señal nunca
    # disparara). Usamos shift(1) hacia el pasado, nada de lookahead.
    qualifies_prev = qualifies.shift(1, fill_value=False)
    first_bar_of_day = qualifies & (~qualifies_prev)

    sma = df["close"].rolling(window=ma_filtro, min_periods=ma_filtro).mean()
    trend_filter = df["close"] > sma  # NaN -> False de forma segura

    entries = (first_bar_of_day & trend_filter).fillna(False).astype(bool)

    # Salida fija hold_bars barras después de la entrada (jueves misma hora).
    # shift hacia adelante en el tiempo de una serie ya conocida (entries) es
    # causal: exits[t] = entries[t - hold_bars], no usa información futura.
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits