import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 60, "int"),
    "n_tendencia": (10, 100, "int"),
    "top_frac": (0.5, 0.85, "float"),
    "hora_cierre": (0, 23, "int"),
    "hold_bars": (3, 40, "int"),
}


def indicators(df, n_rango, n_tendencia, top_frac, hora_cierre, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Rango de las últimas n_rango barras (incluye la barra actual, sin mirar al futuro)
    roll_high = high.rolling(window=n_rango, min_periods=n_rango).max()
    roll_low = low.rolling(window=n_rango, min_periods=n_rango).min()
    span = roll_high - roll_low

    # Posición del cierre dentro del rango, normalizada en [0,1]
    range_pos = (close - roll_low) / span.replace(0, np.nan)

    # Filtro de tendencia
    sma_trend = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    # Hora de la barra (dato instantáneo de la propia barra, no usa información futura)
    session_hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "roll_high": roll_high,
            "roll_low": roll_low,
            "range_pos": range_pos,
            "sma_trend": sma_trend,
            "session_hour": session_hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rango, n_tendencia, top_frac, hora_cierre, hold_bars):
    ind = indicators(df, n_rango, n_tendencia, top_frac, hora_cierre, hold_bars)
    close = df["close"]

    # Barra de cierre de sesión: aquella cuya hora coincide con hora_cierre
    is_close_bar = ind["session_hour"] == hora_cierre

    # Cierre fuerte: en el tercio (o fracción parametrizada) superior del rango reciente
    strong_close = ind["range_pos"] >= top_frac

    # Filtro de tendencia: cierre por encima de la media móvil
    above_trend = close > ind["sma_trend"]

    entries = (is_close_bar & strong_close & above_trend).fillna(False).astype(bool)

    # Reapertura de la sesión siguiente: primera barra cuyo día calendario cambia
    # respecto de la barra anterior (usa solo información pasada, causal).
    dates = pd.Series(df.index.date, index=df.index)
    new_day = (dates != dates.shift(1)).fillna(False)

    # Salida por tiempo: hold_bars barras después de la entrada, usando solo el
    # pasado (un shift positivo desplaza hacia adelante en el tiempo información
    # ya conocida, no introduce datos futuros).
    time_exit = entries.shift(hold_bars).fillna(False).astype(bool)

    exits = (new_day | time_exit).fillna(False).astype(bool)

    return entries, exits