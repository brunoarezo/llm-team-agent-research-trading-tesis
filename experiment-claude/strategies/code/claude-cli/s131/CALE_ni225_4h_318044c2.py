import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Patrón de calendario en Nikkei 4h: compra tras el cierre del día objetivo
# (por defecto martes) con filtro de tendencia de plazo largo.
#
# NOTA SOBRE LA CORRECCIÓN DEL INTENTO ANTERIOR
# El intento previo marcaba "is_last_bar_of_day" comparando el día de la barra
# actual con el día de la SIGUIENTE barra (equivalente a shift(-1)), lo cual
# es información futura: en el momento de decidir la señal de la barra t no
# se puede saber todavía si la barra t+1 pertenece a otro día calendario.
#
# La corrección usa únicamente información pasada: se detecta el PRIMER bloque
# de 4h de un día nuevo comparando el día de la barra actual con el día de la
# barra ANTERIOR (shift(1), esto sí es pasado). La entrada se dispara en esa
# primera barra del día siguiente al día objetivo (dow_entry), es decir, justo
# después de que el día objetivo haya cerrado por completo — el equivalente
# causal más cercano a "cierre de la última barra de 4h del día objetivo".
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "dow_entry": (0, 4, "int"),     # 0=lunes ... 4=viernes: día objetivo del patrón
    "trend_n": (10, 200, "int"),    # ventana de la media de tendencia de plazo largo
    "hold_bars": (2, 30, "int"),    # barras de 4h en posición (mantenimiento fijo)
}


def indicators(df, dow_entry, trend_n, hold_bars):
    close = df["close"]

    # Media de tendencia de plazo largo (solo pasado y barra actual: rolling trailing)
    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    # Día de la semana de cada barra (propiedad intrínseca de su propio timestamp)
    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)

    # Día de la semana de la barra ANTERIOR: shift(1) mira hacia atrás, es pasado
    prev_dow = dow.shift(1)

    out = pd.DataFrame(
        {
            "trend_ma": trend_ma,
            "dow": dow,
            "prev_dow": prev_dow,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dow_entry, trend_n, hold_bars):
    close = df["close"]

    trend_ma = close.rolling(window=trend_n, min_periods=trend_n).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    prev_dow = dow.shift(1)

    # Primera barra de 4h de un día calendario nuevo: solo compara con la barra
    # anterior (pasado), nunca con la siguiente.
    is_new_day = (dow != prev_dow).fillna(False)

    trend_up = (close > trend_ma).fillna(False)
    trend_down = (close < trend_ma).fillna(False)

    # Entrada: primera barra del día siguiente a dow_entry (es decir, justo tras
    # el cierre completo del día objetivo), con filtro de tendencia de plazo largo.
    entries = (prev_dow == dow_entry) & is_new_day & trend_up
    entries = entries.fillna(False).astype(bool)

    # Salida por mantenimiento fijo: hold_bars barras después de cada entrada.
    # shift(hold_bars) con n positivo mira hacia atrás (pasado), es causal.
    hold_exit = entries.shift(hold_bars).fillna(False).astype(bool)

    exits = (hold_exit | trend_down).astype(bool)

    return entries, exits