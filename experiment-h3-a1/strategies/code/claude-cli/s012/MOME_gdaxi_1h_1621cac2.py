import pandas as pd
import numpy as np

PARAM_SPACE = {
    "g": (0.1, 1.5, "float"),
    "sigma_window": (50, 350, "int"),
    "exit_hour": (12, 18, "int"),
    "invalidation_buffer": (0.0, 1.0, "float"),
}


def indicators(df, g, sigma_window, exit_hour, invalidation_buffer):
    sigma_window = int(sigma_window)

    # Día calendario de cada barra, usado como clave de agrupación intradía.
    day = pd.Series(df.index.normalize(), index=df.index)

    # Retornos horarios cerrados y su desviación estándar móvil (solo pasado).
    returns = df["close"].pct_change()
    sigma = returns.rolling(window=sigma_window, min_periods=sigma_window).std()

    # Cierre de la última barra de cada sesión, y su valor para la sesión anterior.
    last_close_per_day = df.groupby(day)["close"].last()
    prev_day_close = last_close_per_day.shift(1)
    prev_close = day.map(prev_day_close)
    prev_close = pd.Series(prev_close.values, index=df.index)

    # Primera barra cerrada de cada sesión (referencia de apertura europea).
    first_bar_mask = df.groupby(day).cumcount() == 0

    # Hueco de apertura calculado únicamente en la primera barra de la sesión,
    # con datos ya cerrados (close de la primera barra vs close de la sesión previa).
    gap = pd.Series(np.nan, index=df.index)
    valid_first = first_bar_mask & prev_close.notna()
    gap[valid_first] = df["close"][valid_first] / prev_close[valid_first] - 1.0
    # Se mantiene disponible el resto de la sesión (dato ya conocido desde la 1ª barra).
    gap = gap.groupby(day).ffill()

    threshold = g * sigma
    invalidation_level = prev_close * (1.0 - invalidation_buffer / 100.0)

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["sigma"] = sigma
    out["threshold"] = threshold
    out["prev_close"] = prev_close
    out["invalidation_level"] = invalidation_level
    out["first_bar"] = first_bar_mask.astype(float)
    return out


def generate_signals(df, g, sigma_window, exit_hour, invalidation_buffer):
    exit_hour = int(exit_hour)
    ind = indicators(df, g, sigma_window, exit_hour, invalidation_buffer)

    first_bar_mask = ind["first_bar"] == 1.0

    # Condición evaluada con la primera barra ya cerrada (07:00 UTC en el enunciado):
    # el hueco alcista supera g * sigma.
    long_gap_signal = (
        first_bar_mask
        & ind["gap"].notna()
        & ind["sigma"].notna()
        & (ind["gap"] > ind["threshold"])
    )

    # Entrada en la apertura de la barra SIGUIENTE a la primera barra ya cerrada.
    entries = long_gap_signal.shift(1).fillna(False).astype(bool)

    # Salida por tiempo: al llegar (o pasar) la hora de cierre de la mañana europea.
    hour = pd.Series(df.index.hour, index=df.index)
    time_exit = hour >= exit_hour

    # Salida por invalidación: el precio vuelve por debajo del close de la sesión previa.
    invalidation_exit = (df["close"] < ind["invalidation_level"]).fillna(False)

    exits = ((time_exit | invalidation_exit) & (~first_bar_mask)).fillna(False).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits