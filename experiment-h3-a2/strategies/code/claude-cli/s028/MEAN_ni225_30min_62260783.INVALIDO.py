import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (10, 60, "int"),      # días para estimar la volatilidad diaria reciente
    "gap_mult": (0.2, 1.5, "float"),    # multiplicador g sobre la volatilidad diaria para el umbral de hueco
    "atr_window": (5, 30, "int"),       # ventana del ATR intradía (barras de 30min) para el stop
    "atr_mult": (0.2, 1.5, "float"),    # margen del stop por debajo del mínimo de la primera barra, en ATR
    "rebound_frac": (0.0, 0.8, "float"),# fracción mínima del rango de la primera barra en la que debe cerrar (filtro "no caída libre")
}


def _session_masks(df):
    """Calcula, sin usar información futura de precio, la marca de apertura y
    de cierre de cada sesión a partir de la estructura de calendario del
    índice (no de datos de precio)."""
    date_key = pd.Series(df.index.normalize(), index=df.index)
    # Apertura de sesión: la fecha cambia respecto a la barra anterior (solo mira hacia atrás)
    is_session_open = date_key.ne(date_key.shift(1))

    # Cierre de sesión: última marca temporal de cada día (estructura de calendario,
    # no de precio; equivale a conocer de antemano el horario de negociación)
    ts_series = pd.Series(df.index, index=df.index)
    last_ts_of_day = ts_series.groupby(date_key).transform("max")
    is_session_close = ts_series.eq(last_ts_of_day)

    return is_session_open, is_session_close, date_key


def indicators(df, vol_window, gap_mult, atr_window, atr_mult, rebound_frac):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    is_session_open, is_session_close, date_key = _session_masks(df)

    # Cierre de la sesión anterior, propagado hacia adelante (solo usa el pasado)
    session_close_price = close.where(is_session_close)
    session_prev_close = session_close_price.ffill()

    # Hueco de apertura de la sesión actual
    gap = open_ / session_prev_close - 1.0

    # Mínimo, máximo y cierre de la primera barra del día, propagados durante la sesión
    first_bar_low = low.where(is_session_open).ffill()

    # Posición del cierre dentro del rango de la barra (solo tiene sentido en la
    # propia primera barra, se calcula por barra sin usar datos futuros)
    bar_range = (high - low).replace(0.0, np.nan)
    rebound_ratio = ((close - low) / bar_range).fillna(0.0)

    # Volatilidad diaria reciente de retornos cierre-a-cierre, usando solo sesiones
    # ya completadas (no la sesión en curso)
    daily_close = close[is_session_close]
    daily_ret = daily_close.pct_change()
    daily_vol = daily_ret.rolling(vol_window, min_periods=vol_window).std()
    daily_vol_full = daily_vol.reindex(df.index).ffill()

    gap_threshold = -gap_mult * daily_vol_full

    # ATR intradía (trailing, causal) para el margen del stop
    bar_prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - bar_prev_close).abs(),
            (low - bar_prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    stop_level = first_bar_low - atr_mult * atr

    out = pd.DataFrame(
        {
            "gap": gap,
            "gap_threshold": gap_threshold,
            "daily_vol": daily_vol_full,
            "rebound_ratio": rebound_ratio,
            "atr": atr,
            "first_bar_low": first_bar_low,
            "session_prev_close": session_prev_close,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_window, gap_mult, atr_window, atr_mult, rebound_frac):
    ind = indicators(df, vol_window, gap_mult, atr_window, atr_mult, rebound_frac)
    is_session_open, is_session_close, _ = _session_masks(df)

    close = df["close"]

    entries = (
        is_session_open
        & (ind["gap"] < ind["gap_threshold"])
        & (ind["rebound_ratio"] >= rebound_frac)
    ).fillna(False)

    gap_closed = close >= ind["session_prev_close"]
    stop_hit = close < ind["stop_level"]

    exits = (is_session_close | gap_closed | stop_hit).fillna(False)

    return entries, exits