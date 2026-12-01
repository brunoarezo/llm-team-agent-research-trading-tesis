import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Patron intradia SP500 30min: compra en el flujo de rebalanceo de cierre
# de dias con apertura debil (ETFs apalancados obligados a comprar al cierre
# para restaurar exposicion tras una caida intradia).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "hora_entrada": (13.0, 15.5, "float"),   # hora (decimal) de la barra de entrada, tramo previo al cierre
    "umbral_caida": (0.001, 0.02, "float"),  # caida minima intradia exigida (fraccion, ej 0.005 = 0.5%)
    "n_trend": (5, 30, "int"),               # ventana (dias) de la media movil de cierres diarios
    "buffer_trend": (0.95, 1.05, "float"),   # multiplicador de holgura sobre la media de tendencia
    "hold_bars": (1, 10, "int"),             # barras maximas en posicion tras la entrada
}


def _time_to_hm(hora):
    """Convierte una hora decimal (ej 14.5) en (hora, minuto) alineado a barras de 30min."""
    hour = int(math.floor(hora))
    minute = 30 if (hora - hour) >= 0.5 else 0
    return hour, minute


def indicators(df, hora_entrada, umbral_caida, n_trend, buffer_trend, hold_bars):
    dates = df.index.normalize()

    # Open de la primera barra de cada sesion (conocido desde el inicio de esa barra, no es futuro).
    session_open = df.groupby(dates)["open"].transform("first")

    # Close de la barra YA CERRADA anterior dentro de la sesion.
    prev_bar_close = df.groupby(dates)["close"].shift(1)

    # Retorno acumulado de la sesion hasta la barra anterior cerrada.
    cum_return = prev_bar_close / session_open - 1.0

    # Serie diaria de cierres (aprox. cierre oficial = ultimo close intradia del dia).
    daily_close = df["close"].resample("1D").last().dropna()

    # Media movil de n_trend cierres diarios y cierre diario previo, ambos desplazados
    # un dia para que en la sesion actual solo se use informacion de dias YA cerrados.
    daily_ma = daily_close.rolling(n_trend).mean().shift(1)
    prev_daily_close = daily_close.shift(1)

    prev_daily_close_mapped = pd.Series(dates.map(prev_daily_close).values, index=df.index)
    daily_ma_mapped = pd.Series(dates.map(daily_ma).values, index=df.index)

    trend_threshold = daily_ma_mapped * buffer_trend

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["prev_bar_close"] = prev_bar_close
    out["cum_return"] = cum_return
    out["prev_daily_close"] = prev_daily_close_mapped
    out["daily_ma_trend"] = daily_ma_mapped
    out["trend_threshold"] = trend_threshold
    return out


def generate_signals(df, hora_entrada, umbral_caida, n_trend, buffer_trend, hold_bars):
    ind = indicators(df, hora_entrada, umbral_caida, n_trend, buffer_trend, hold_bars)
    dates = df.index.normalize()

    hour, minute = _time_to_hm(hora_entrada)
    bar_time_match = (df.index.hour == hour) & (df.index.minute == minute)

    # Excluir la primera barra de la sesion (no hay "barra cerrada anterior" real dentro del dia).
    not_first_bar = df.groupby(dates).cumcount() > 0

    weak_open = ind["cum_return"] < -umbral_caida
    trend_ok = ind["prev_daily_close"] > ind["trend_threshold"]

    entries = (bar_time_match & not_first_bar & weak_open & trend_ok).fillna(False).astype(bool)

    # Ultima barra de cada sesion de contado (salida estructural al cierre).
    is_last_bar = (df.groupby(dates).cumcount(ascending=False) == 0)

    # Posicion entera de la ultima barra de cada sesion, para limitar el hold_bars al cierre.
    pos_series = pd.Series(np.arange(len(df)), index=df.index)
    session_last_pos = pos_series.groupby(dates).transform("max")

    exits = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        last_pos = int(session_last_pos.iloc[pos])
        exit_pos = min(pos + int(hold_bars), last_pos)
        exits.iloc[exit_pos] = True

    exits = (exits | is_last_bar).astype(bool)

    return entries, exits