import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_range_bars": (4, 24, "int"),
    "atr_mult": (0.3, 3.0, "float"),
    "atr_period": (5, 30, "int"),
    "vol_lookback_sessions": (10, 40, "int"),
    "target_mult": (0.5, 2.5, "float"),
}

# Horario fijo del mercado de efectivo alemán (Xetra), en minutos desde medianoche.
# No son parámetros libres: son un hecho del calendario de mercado, no una variable
# a optimizar.
_MARKET_OPEN_MIN = 9 * 60          # 09:00
_MARKET_CLOSE_MIN = 17 * 60 + 30   # 17:30


def _core(df, n_range_bars, atr_mult, atr_period, vol_lookback_sessions, target_mult):
    """Calcula todas las series continuas intermedias que necesitan tanto
    indicators() como generate_signals(). No usa ninguna información futura:
    todo rolling/ffill/shift mira exclusivamente hacia atrás."""

    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    minute_of_day = df.index.hour * 60 + df.index.minute
    session_date = df.index.normalize()  # timestamp a medianoche, clave de día de trading

    in_session_bool = (minute_of_day >= _MARKET_OPEN_MIN) & (minute_of_day < _MARKET_CLOSE_MIN)
    in_session = pd.Series(in_session_bool, index=df.index)

    cum_in_session = in_session.groupby(session_date).cumsum()
    total_in_session = in_session.groupby(session_date).transform("sum")
    is_first_session_bar = in_session & (cum_in_session == 1)
    is_last_session_bar = in_session & (cum_in_session == total_in_session) & (total_in_session > 0)

    # --- Rango de compresión: N barras de 30min INMEDIATAMENTE anteriores a la
    # apertura. shift(1) excluye la barra actual del rolling, de modo que en la
    # barra de apertura el rango solo contiene información ya conocida.
    range_high_raw = high.rolling(n_range_bars, min_periods=n_range_bars).max().shift(1)
    range_low_raw = low.rolling(n_range_bars, min_periods=n_range_bars).min().shift(1)

    range_high_open = range_high_raw.where(is_first_session_bar)
    range_low_open = range_low_raw.where(is_first_session_bar)

    # Se "congela" el rango durante toda la sesión (forward-fill dentro de cada
    # día, nunca hacia atrás), para poder compararlo con cada barra intradía
    # posterior sin recalcularlo con datos futuros.
    range_high = range_high_open.groupby(session_date).ffill()
    range_low = range_low_open.groupby(session_date).ffill()
    range_width = range_high - range_low

    # --- ATR(atr_period) diario, conocido ANTES de que empiece la sesión del día:
    # se calcula con velas diarias hasta el día anterior (shift(1)).
    daily = df.resample("D").agg({"high": "max", "low": "min", "close": "last"}).dropna(how="all")
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_period, min_periods=atr_period).mean().shift(1)

    atr_intraday = pd.Series(session_date, index=df.index).map(atr_daily)

    # --- Volumen de la barra de ruptura vs mediana histórica de esa misma hora
    # del día en las últimas `vol_lookback_sessions` sesiones (excluyendo la
    # barra actual mediante shift(1)).
    min_periods_vol = max(3, vol_lookback_sessions // 4)
    vol_median = volume.groupby(minute_of_day).transform(
        lambda s: s.rolling(vol_lookback_sessions, min_periods=min_periods_vol).median().shift(1)
    )

    target_level = range_high + target_mult * range_width

    return {
        "in_session": in_session,
        "is_last_session_bar": is_last_session_bar,
        "session_date": session_date,
        "range_high": range_high,
        "range_low": range_low,
        "range_width": range_width,
        "atr_intraday": atr_intraday,
        "vol_median": vol_median,
        "target_level": target_level,
    }


def indicators(df, n_range_bars, atr_mult, atr_period, vol_lookback_sessions, target_mult):
    c = _core(df, n_range_bars, atr_mult, atr_period, vol_lookback_sessions, target_mult)

    out = pd.DataFrame(index=df.index)
    out["range_high"] = c["range_high"]
    out["range_low"] = c["range_low"]
    out["range_width"] = c["range_width"]
    out["atr_daily"] = c["atr_intraday"]
    out["atr_threshold"] = atr_mult * c["atr_intraday"]
    out["vol_median"] = c["vol_median"]
    out["target_level"] = c["target_level"]
    return out


def generate_signals(df, n_range_bars, atr_mult, atr_period, vol_lookback_sessions, target_mult):
    c = _core(df, n_range_bars, atr_mult, atr_period, vol_lookback_sessions, target_mult)

    close = df["close"]
    volume = df["volume"]
    in_session = c["in_session"]
    session_date = c["session_date"]
    range_high = c["range_high"]
    range_low = c["range_low"]
    range_width = c["range_width"]
    atr_intraday = c["atr_intraday"]
    vol_median = c["vol_median"]
    target_level = c["target_level"]

    is_compressed = range_width < (atr_mult * atr_intraday)
    is_breakout = close > range_high
    has_volume_confirmation = volume > vol_median

    breakout_raw = in_session & is_breakout & is_compressed & has_volume_confirmation
    breakout_raw = breakout_raw.fillna(False)

    # Solo la primera ruptura del día cuenta como entrada.
    entries = breakout_raw & (breakout_raw.groupby(session_date).cumsum() == 1)

    stop_hit = in_session & (close < range_low)
    target_hit = in_session & (close >= target_level)
    forced_close = c["is_last_session_bar"]

    exits = stop_hit.fillna(False) | target_hit.fillna(False) | forced_close.fillna(False)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits