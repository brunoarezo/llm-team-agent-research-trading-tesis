import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (13, 15, "int"),
    "n_barras": (1, 5, "int"),
    "umbral_sigma": (0.2, 1.5, "float"),
    "ventana_tend": (100, 800, "int"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, hora_entrada, n_barras, umbral_sigma, ventana_tend, hold_bars):
    close = df["close"]

    # Retorno de 1 barra (para medir dispersión reciente, sin mirar al futuro)
    ret1 = close.pct_change()

    # Ventana de volatilidad derivada de ventana_tend (evita un 6to parámetro libre)
    vol_window = max(30, ventana_tend // 2)
    vol = ret1.rolling(vol_window, min_periods=vol_window).std()

    # Retorno acumulado de las últimas n_barras barras cerradas (estrictamente pasado)
    ret_n = close.pct_change(n_barras)

    # Media móvil de largo plazo para el filtro de régimen/tendencia
    sma_tend = close.rolling(ventana_tend, min_periods=ventana_tend).mean()

    # Hora de la barra actual (dato disponible en el momento de la propia barra)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "ret_n": ret_n,
            "vol": vol,
            "sma_tend": sma_tend,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, n_barras, umbral_sigma, ventana_tend, hold_bars):
    ind = indicators(df, hora_entrada, n_barras, umbral_sigma, ventana_tend, hold_bars)
    close = df["close"]

    # (1) Debilidad del tramo final: retorno reciente por debajo de -umbral_sigma desvíos
    cond_debilidad = ind["ret_n"] < (-umbral_sigma * ind["vol"])

    # (2) Filtro de régimen: solo comprar la caída de cierre en tendencia de fondo alcista
    cond_tendencia = close > ind["sma_tend"]

    # (3) Ventana horaria acotada al tramo final de la sesión (dato de la propia barra)
    cond_hora = ind["hour"] == hora_entrada

    entries = (cond_debilidad & cond_tendencia & cond_hora).fillna(False)

    # Salida a horizonte fijo: hold_bars barras después de la entrada (cruza la reapertura).
    # shift(hold_bars) con hold_bars positivo solo usa información pasada (la propia entrada),
    # nunca información futura.
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits