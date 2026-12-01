import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 21, "int"),
    "umbral_debilidad": (-0.02, 0.0, "float"),
    "ventana_min": (5, 60, "int"),
    "hold_bars": (1, 5, "int"),
}


def _session_building_blocks(df, ventana_min):
    """Construye los bloques continuos reutilizados por indicators() y
    generate_signals(), todos usando solo información ya cerrada."""
    close = df["close"]
    low = df["low"]
    open_ = df["open"]

    # Clave de día calendario para agrupar la sesión (no mira el futuro:
    # el primer bar del día ya ocurrió antes que cualquier bar posterior
    # del mismo día).
    date_key = pd.Series(df.index.date, index=df.index)
    day_open = open_.groupby(date_key).transform("first")

    # Retorno acumulado desde la apertura del día hasta la barra ANTERIOR
    # a la actual (todo cerrado, sin mirar la barra en curso).
    prev_close = close.shift(1)
    cum_return_prev = (prev_close - day_open) / day_open

    # Mínimo móvil de 'low' terminado 2 barras atrás (no incluye la barra
    # actual ni la anterior), usado para filtrar "nuevo mínimo".
    rolling_min_low = low.rolling(ventana_min, min_periods=1).min().shift(2)

    return day_open, cum_return_prev, prev_close, rolling_min_low


def indicators(df, hora_entrada, umbral_debilidad, ventana_min, hold_bars):
    day_open, cum_return_prev, prev_close, rolling_min_low = _session_building_blocks(
        df, ventana_min
    )

    out = pd.DataFrame(index=df.index)
    out["day_open"] = day_open
    out["cum_return_prev"] = cum_return_prev
    out["prev_close"] = prev_close
    out["rolling_min_low_shifted"] = rolling_min_low
    out["hour"] = df.index.hour
    out["dayofweek"] = df.index.dayofweek
    out["is_friday"] = (df.index.dayofweek == 4).astype(int)
    out["is_entry_hour"] = (df.index.hour == hora_entrada).astype(int)
    out["umbral_debilidad"] = umbral_debilidad
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, hora_entrada, umbral_debilidad, ventana_min, hold_bars):
    day_open, cum_return_prev, prev_close, rolling_min_low = _session_building_blocks(
        df, ventana_min
    )

    is_friday = pd.Series(df.index.dayofweek == 4, index=df.index)
    is_entry_hour = pd.Series(df.index.hour == hora_entrada, index=df.index)

    # Debilidad real: el tramo de la sesión ya transcurrido va perdiendo
    # respecto a la apertura del día en más de 'umbral_debilidad' (negativo).
    is_weak = cum_return_prev < umbral_debilidad

    # Filtro de "no caída estructural": la barra anterior no debe estar
    # marcando un mínimo nuevo respecto a una ventana ya cerrada.
    not_new_low = prev_close > rolling_min_low

    entries = (is_friday & is_entry_hour & is_weak & not_new_low).fillna(False)
    entries = entries.astype(bool)

    # Salida 'hold_bars' barras después de la entrada (barras de la propia
    # serie, que solo contiene sesión regular), sin usar información futura:
    # es simplemente la programación hacia adelante de un evento ya decidido.
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits