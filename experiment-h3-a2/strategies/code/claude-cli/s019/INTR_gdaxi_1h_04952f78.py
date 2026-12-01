import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "n_tend": (20, 200, "int"),
    "k_gap": (0.5, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
    "stop_vol": (0.5, 3.0, "float"),
}

# Horas fijas (UTC) del calendario de la sesión de contado alemana sobre barras de 1h.
# No son parámetros libres: son un hecho de calendario, no un grado de libertad de la tesis.
_HORA_OPEN = 7    # primera barra tras la apertura de Xetra (07:00-08:00 UTC)
_HORA_CLOSE = 15  # barra que contiene el cierre de Xetra (15:00-16:00 UTC)


def indicators(df, n_vol, n_tend, k_gap, hold_bars, stop_vol):
    close = df["close"]
    low = df["low"]
    idx = df.index

    hour = pd.Series(idx.hour, index=idx)

    is_open_bar = (hour == _HORA_OPEN)
    is_close_bar = (hour == _HORA_CLOSE)

    # Retorno horario y su volatilidad, calculados solo con barras ya cerradas
    # ANTERIORES a la barra actual (shift adicional) para no contaminar la
    # referencia de volatilidad con el propio hueco nocturno que se está midiendo.
    hourly_ret = np.log(close / close.shift(1))
    vol_roll = hourly_ret.rolling(window=n_vol, min_periods=n_vol).std()
    vol_lag = vol_roll.shift(1)

    # Media móvil de tendencia de fondo (usa barras cerradas hasta la actual inclusive).
    ma_tend = close.rolling(window=n_tend, min_periods=n_tend).mean()

    # Cierre de la sesión europea anterior: se toma el cierre de la barra de
    # cierre (hora_close) y se propaga hacia delante. En la barra de apertura
    # del día siguiente esto equivale exactamente al cierre europeo previo,
    # porque la barra de cierre de HOY todavía no ha ocurrido.
    session_close_raw = close.where(is_close_bar)
    prev_session_close = session_close_raw.ffill()

    # Retorno nocturno: solo tiene sentido evaluado en la barra de apertura.
    night_ret = np.log(close / prev_session_close)
    night_ret = night_ret.where(is_open_bar)

    # Umbral de hueco bajista (negativo) en función de la volatilidad horaria.
    gap_threshold = -k_gap * vol_lag

    # Mínimo de la barra de apertura y volatilidad de referencia, congelados
    # (propagados) durante el resto de la sesión para fijar el nivel de stop.
    open_bar_low = low.where(is_open_bar).ffill()
    vol_at_open = vol_lag.where(is_open_bar).ffill()
    stop_level = open_bar_low * np.exp(-stop_vol * vol_at_open)

    out = pd.DataFrame(index=idx)
    out["hour"] = hour
    out["is_open_bar"] = is_open_bar
    out["is_close_bar"] = is_close_bar
    out["hourly_ret"] = hourly_ret
    out["vol_lag"] = vol_lag
    out["ma_tend"] = ma_tend
    out["prev_session_close"] = prev_session_close
    out["night_ret"] = night_ret
    out["gap_threshold"] = gap_threshold
    out["open_bar_low"] = open_bar_low
    out["vol_at_open"] = vol_at_open
    out["stop_level"] = stop_level
    return out


def generate_signals(df, n_vol, n_tend, k_gap, hold_bars, stop_vol):
    ind = indicators(df, n_vol, n_tend, k_gap, hold_bars, stop_vol)
    idx = df.index
    close = df["close"]

    is_open_bar = ind["is_open_bar"].astype(bool)
    is_close_bar = ind["is_close_bar"].astype(bool)
    night_ret = ind["night_ret"]
    gap_threshold = ind["gap_threshold"]
    ma_tend = ind["ma_tend"]
    prev_session_close = ind["prev_session_close"]
    stop_level = ind["stop_level"]

    # (a) hueco nocturno suficientemente negativo, (b) tendencia de fondo alcista.
    cond_gap = (night_ret < gap_threshold)
    cond_trend = (close > ma_tend)

    raw_signal = is_open_bar & cond_gap.fillna(False) & cond_trend.fillna(False)
    raw_signal = raw_signal.fillna(False).astype(bool)

    # La entrada se ejecuta en la apertura de la barra SIGUIENTE a la de apertura europea.
    entries = raw_signal.shift(1, fill_value=False)
    entries = pd.Series(entries, index=idx).fillna(False).astype(bool)

    # Salida (a): expiración por número de barras desde la entrada.
    time_exit = entries.shift(hold_bars, fill_value=False)
    time_exit = pd.Series(time_exit, index=idx).fillna(False).astype(bool)

    # Salida (a, cierre forzoso): barra de cierre de la sesión europea del día.
    forced_session_close = is_close_bar

    # Salida (b): el hueco se ha cerrado (precio recupera el cierre europeo anterior).
    gap_closed = (close >= prev_session_close)
    gap_closed = gap_closed.fillna(False).astype(bool)

    # Salida (c): stop, el cierre perfora el mínimo de la apertura menos margen de volatilidad.
    stop_hit = (close < stop_level)
    stop_hit = stop_hit.fillna(False).astype(bool)

    exits = time_exit | forced_session_close | gap_closed | stop_hit
    exits = pd.Series(exits, index=idx).fillna(False).astype(bool)

    entries = entries.reindex(idx, fill_value=False).astype(bool)
    exits = exits.reindex(idx, fill_value=False).astype(bool)

    return entries, exits