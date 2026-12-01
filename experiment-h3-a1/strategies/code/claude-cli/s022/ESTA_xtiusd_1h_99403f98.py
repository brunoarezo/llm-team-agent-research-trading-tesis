"""
Prima de fin de semana en el crudo (xtiusd, 1h)
------------------------------------------------
Entra en el cierre de la última barra de cada viernes (aproximada de forma
causal, sin usar información futura) si el precio está en tendencia alcista
de fondo, y cierra en el cierre de la barra número h_salida de la nueva
semana, sin objetivo ni stop.

Nota sobre causalidad: identificar "la última barra con datos de cada
viernes" en tiempo real es imposible sin mirar al futuro (no se sabe si
llegará otra barra del mismo viernes). Se aproxima de forma 100% causal con
un disparo de flanco: la PRIMERA barra del viernes cuya hora alcanza el
umbral `hora_entrada` activa la entrada (y solo esa, gracias al flanco de
subida calculado con shift(1), que solo mira hacia atrás). Cuanto más alto
el umbral, más cerca queda de la barra de cierre real de la semana.
"""

import pandas as pd

PARAM_SPACE = {
    "n_trend": (50, 500, "int"),
    "h_salida": (1, 8, "int"),
    "hora_entrada": (8, 22, "int"),
}


def indicators(df, n_trend, h_salida, hora_entrada):
    close = df["close"]
    idx = df.index

    # Filtro de régimen: media móvil causal (ventana termina en la barra actual)
    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()
    trend_diff = close - sma_trend

    # Atributos derivados exclusivamente de la marca temporal de la propia
    # barra (no dependen de ninguna otra fila, luego no hay fuga de futuro)
    hour_of_day = pd.Series(idx.hour, index=idx).astype(float)
    weekday = pd.Series(idx.dayofweek, index=idx).astype(float)

    # Periodo semanal (lunes-domingo) de cada barra, función únicamente de
    # su propia marca temporal
    week_period = pd.Series(idx.to_period("W"), index=idx)

    # Posición secuencial de la barra dentro de su semana: cumcount solo usa
    # el orden y las filas ya vistas del grupo (pasado + presente), nunca
    # cuántas filas tendrá el grupo en total -> es causal
    bars_since_week_start = df.groupby(week_period).cumcount().astype(float)

    out = pd.DataFrame(
        {
            "sma_trend": sma_trend,
            "trend_diff": trend_diff,
            "hour_of_day": hour_of_day,
            "weekday": weekday,
            "bars_since_week_start": bars_since_week_start,
        },
        index=idx,
    )
    return out


def generate_signals(df, n_trend, h_salida, hora_entrada):
    close = df["close"]
    idx = df.index

    ind = indicators(df, n_trend, h_salida, hora_entrada)

    # --- Entradas: primer bar de cada viernes que alcanza hora_entrada ---
    is_friday = pd.Series(idx.dayofweek == 4, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    day = pd.Series(idx.normalize(), index=idx)

    past_threshold = is_friday & (hour >= hora_entrada)

    # shift(1) dentro de cada día: solo mira la barra ANTERIOR del mismo día
    # (pasado), nunca la siguiente -> causal
    past_threshold_prev = (
        past_threshold.groupby(day).shift(1).fillna(False).astype(bool)
    )

    # Flanco de subida: True únicamente en la primera barra del viernes que
    # cruza el umbral horario, evitando entradas repetidas el mismo día
    entry_trigger = past_threshold & (~past_threshold_prev)

    uptrend = close > ind["sma_trend"]

    entries = (entry_trigger & uptrend).fillna(False).astype(bool)

    # --- Salidas: barra número h_salida (1-indexado) de la nueva semana ---
    exits = (ind["bars_since_week_start"] == (h_salida - 1)).fillna(False).astype(bool)

    return entries, exits