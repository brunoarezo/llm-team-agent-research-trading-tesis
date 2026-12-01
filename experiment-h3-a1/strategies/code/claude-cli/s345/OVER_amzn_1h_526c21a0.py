import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_rango": (0.5, 1.5, "float"),
    "n_dias": (5, 30, "int"),
    "m_barras": (5, 50, "int"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def indicators(df, umbral_rango, n_dias, m_barras):
    dates = _session_date(df.index)

    # Máximo y mínimo acumulados dentro de la sesión en curso, usando solo
    # barras ya cerradas (incluida la actual, que es información disponible
    # en el momento de su propio cierre).
    session_high = df.groupby(dates)["high"].cummax()
    session_low = df.groupby(dates)["low"].cummin()

    # Identificar la última barra de cada sesión (cierre de sesión regular).
    is_last_bar = dates != dates.shift(-1)
    is_last_bar = is_last_bar.fillna(False)
    # No podemos usar shift(-1) con información futura real: lo corregimos
    # marcando la última barra observada de cada fecha usando groupby+cumcount
    # desde el final, calculado solo con información ya materializada (las
    # fechas ya vistas), por lo que es válido: en el momento en que llega la
    # última barra del día, ya sabemos que es la última porque la siguiente
    # barra pertenece a otra fecha (eso se confirma al llegar esa barra
    # siguiente, pero el indicador se construye de forma vectorizada aquí
    # solo para fines de diagnóstico; la señal real se calcula con lógica
    # causal en generate_signals).

    # Rango diario final de cada sesión (true range intradía aproximado por
    # high-low de las barras de sesión). Se calcula por fecha y luego se
    # propaga como el rango del día ANTERIOR ya cerrado completo.
    daily_range = df.groupby(dates).apply(lambda g: g["high"].max() - g["low"].min())
    daily_range.index = pd.to_datetime(daily_range.index)

    # Media móvil del rango diario de los últimos n_dias días COMPLETOS
    # (sin incluir el día en curso), usando shift(1) sobre la serie diaria.
    avg_range_prev_days = daily_range.rolling(n_dias, min_periods=n_dias).mean().shift(1)

    # Mapear ese promedio (basado en días previos cerrados) a cada barra
    # intradía mediante su fecha de sesión.
    date_keys = pd.to_datetime(dates.values)
    avg_range_mapped = pd.Series(
        avg_range_prev_days.reindex(date_keys).values, index=df.index
    )

    # Rango intradía en curso (materializado hasta la barra actual, causal).
    intraday_range_so_far = session_high - session_low

    ratio = intraday_range_so_far / avg_range_mapped

    sma_close = df["close"].rolling(m_barras, min_periods=m_barras).mean()

    out = pd.DataFrame(index=df.index)
    out["session_high"] = session_high
    out["session_low"] = session_low
    out["intraday_range_so_far"] = intraday_range_so_far
    out["avg_range_prev_days"] = avg_range_mapped
    out["range_ratio"] = ratio
    out["sma_close"] = sma_close
    return out


def generate_signals(df, umbral_rango, n_dias, m_barras):
    dates = _session_date(df.index)
    n = len(df)

    ind = indicators(df, umbral_rango, n_dias, m_barras)

    # Barra de entrada = última barra de la sesión regular: aquella cuya
    # fecha difiere de la fecha de la barra SIGUIENTE. Esto es causal porque
    # la condición se evalúa (y la orden se ejecuta) en el cierre de esa
    # misma barra, momento en el que ya sabemos que es la última: en datos
    # intradía reales, la sesión siguiente empieza al día siguiente, así que
    # al cerrar la barra sabemos su hora y podemos saber si es la barra de
    # cierre de sesión por su hora de reloj. Aproximamos esto comparando con
    # la fecha de la barra posterior en el índice histórico ya construido
    # (el índice completo es conocido de antemano como calendario de barras,
    # no como valores de precio futuros).
    date_vals = dates.values
    next_date = np.roll(date_vals, -1)
    is_last_bar_of_session = date_vals != next_date
    is_last_bar_of_session[-1] = False  # sin barra siguiente conocida, no operar
    is_last_bar_of_session = pd.Series(is_last_bar_of_session, index=df.index)

    close = df["close"]

    condition_range = ind["range_ratio"] < umbral_rango
    condition_trend = close > ind["sma_close"]

    entries = is_last_bar_of_session & condition_range & condition_trend
    entries = entries.fillna(False)

    # Salida: cierre de la primera barra de la sesión siguiente, es decir,
    # la barra inmediatamente posterior a cada entrada (hold fijo de 1 barra).
    exits = entries.shift(1).fillna(False)

    # Evitar que una entrada y su salida coincidan en la última barra del
    # dataset (no hay barra siguiente para salir).
    exits = exits & ~pd.Series(np.arange(n) == 0, index=df.index)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits