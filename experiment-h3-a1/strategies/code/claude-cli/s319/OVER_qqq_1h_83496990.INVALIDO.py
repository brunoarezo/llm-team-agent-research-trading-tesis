import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ma_n": (5, 30, "int"),        # SMA de cierres de sesión (dias)
    "atr_n": (5, 30, "int"),       # ventana ATR diario (dias previos)
    "atr_mult": (0.5, 2.5, "float"),  # umbral de rango contenido vs ATR
}


def _session_keys(df):
    """Clave de día de sesión y máscaras de primera/última barra del día,
    calculadas únicamente a partir de la grilla temporal (no de precios)."""
    date_key = pd.Series(df.index.normalize(), index=df.index)
    ts = pd.Series(df.index, index=df.index)

    day_max_ts = ts.groupby(date_key).transform("max")
    day_min_ts = ts.groupby(date_key).transform("min")

    is_last_bar = ts.eq(day_max_ts)
    is_first_bar = ts.eq(day_min_ts)
    return date_key, is_last_bar, is_first_bar


def _daily_levels(df, date_key, ma_n, atr_n):
    """Agregados diarios (solo con datos del propio día o de días anteriores)
    y su mapeo de vuelta a la grilla intradía, sin usar información futura."""
    day_high = df.groupby(date_key)["high"].max()
    day_low = df.groupby(date_key)["low"].min()
    day_close = df.groupby(date_key)["close"].last()

    prev_close = day_close.shift(1)
    tr = pd.concat(
        [
            (day_high - day_low).abs(),
            (day_high - prev_close).abs(),
            (day_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    # ATR "de días previos": excluye explícitamente el rango del día en curso
    atr_prev_days = atr.shift(1)

    # SMA de cierres de sesión (incluye el cierre del día actual, que solo
    # se conoce -y solo se usa- en la última barra de ese mismo día)
    sma_close = day_close.rolling(ma_n, min_periods=ma_n).mean()

    return day_high, day_low, atr_prev_days, sma_close


def _map_only_on_last_bar(df, date_key, is_last_bar, daily_series):
    """Traslada un valor diario a la grilla intradía únicamente en la barra
    de cierre de sesión, y lo propaga hacia adelante (ffill) para el resto
    de barras -> nunca usa un valor calculado con datos futuros a la barra."""
    mapped = date_key.map(daily_series)
    out = pd.Series(np.nan, index=df.index)
    out[is_last_bar] = mapped[is_last_bar]
    return out.ffill()


def indicators(df, ma_n, atr_n, atr_mult):
    date_key, is_last_bar, is_first_bar = _session_keys(df)
    day_high_run = df.groupby(date_key)["high"].cummax()
    day_low_run = df.groupby(date_key)["low"].cummin()
    day_range_run = day_high_run - day_low_run
    day_mid_run = (day_high_run + day_low_run) / 2.0

    _, _, atr_prev_days, sma_close = _daily_levels(df, date_key, ma_n, atr_n)

    atr_prev = _map_only_on_last_bar(df, date_key, is_last_bar, atr_prev_days)
    sma_session = _map_only_on_last_bar(df, date_key, is_last_bar, sma_close)

    out = pd.DataFrame(index=df.index)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["day_range_running"] = day_range_run
    out["day_mid_running"] = day_mid_run
    out["atr_prev_days"] = atr_prev
    out["atr_threshold"] = atr_prev * atr_mult
    out["sma_session_close"] = sma_session
    out["close"] = df["close"]
    return out


def generate_signals(df, ma_n, atr_n, atr_mult):
    ind = indicators(df, ma_n, atr_n, atr_mult)

    is_last_bar = ind["is_last_bar"] > 0.5
    is_first_bar = ind["is_first_bar"] > 0.5

    cond_trend = ind["close"] > ind["sma_session_close"]
    cond_contained_range = ind["day_range_running"] < ind["atr_threshold"]
    cond_lower_half = ind["close"] < ind["day_mid_running"]

    valid = ind["sma_session_close"].notna() & ind["atr_threshold"].notna()

    entries = is_last_bar & cond_trend & cond_contained_range & cond_lower_half & valid
    exits = is_first_bar

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits