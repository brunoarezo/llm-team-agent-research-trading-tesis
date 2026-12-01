import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),        # dias para el ATR diario aproximado (14 tipico)
    "k_ext": (0.3, 3.0, "float"),        # umbral K de extension del hueco a la baja
    "max_range_atr": (1.0, 5.0, "float"),# rango maximo (en ATR) de la barra de apertura
    "stop_atr_mult": (0.1, 1.5, "float"),# distancia del stop bajo el minimo de apertura
    "max_hold_bars": (5, 40, "int"),     # barras maximas en mercado (proxy de "cierre de sesion")
}


def _session_context(df, atr_period):
    """
    Construye, de forma estrictamente causal, el contexto de sesion necesario:
    - date_key: fecha de cada barra (propia de la barra, no informacion futura).
    - is_open_bar: primera barra de cada sesion (cuenta acumulada desde el
      inicio del dia, solo mira hacia atras).
    - atr_series: ATR(atr_period) diario aproximado a partir de barras de 15min,
      calculado con datos de dias COMPLETOS anteriores (shift(1) tras el rolling),
      y propagado a las barras intradía del dia en curso.
    - prev_session_close: cierre de la sesion anterior (dia D-1), propagado a
      todas las barras del dia D.
    - open_bar_low / open_bar_range: valores de la barra de apertura del dia,
      conocidos desde que esa barra cierra y propagados hacia adelante SOLO
      dentro del mismo dia (ffill dentro de cada grupo, jamas hacia atras).
    - bars_since_open: numero de barras transcurridas desde el inicio del dia
      (0 en la barra de apertura), usado como proxy causal de "fin de sesion"
      sin necesitar mirar la barra siguiente (evita cualquier "is_last_bar").
    """
    date_key = df.index.normalize()

    # --- Barras diarias aproximadas a partir de las barras de 15min ---
    daily_high = df["high"].groupby(date_key).max()
    daily_low = df["low"].groupby(date_key).min()
    daily_close = df["close"].groupby(date_key).last()
    daily_prev_close = daily_close.shift(1)

    tr1 = daily_high - daily_low
    tr2 = (daily_high - daily_prev_close).abs()
    tr3 = (daily_low - daily_prev_close).abs()
    daily_tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    min_p = max(2, atr_period // 2)
    daily_atr = daily_tr.rolling(atr_period, min_periods=min_p).mean()

    # Solo se usa el ATR calculado con dias YA CERRADOS antes del dia en curso.
    daily_atr_prev = daily_atr.shift(1)
    daily_close_prev = daily_close.shift(1)

    key_series = pd.Series(date_key, index=df.index)
    atr_series = key_series.map(daily_atr_prev)
    prev_session_close = key_series.map(daily_close_prev)

    grouped = df.groupby(date_key)
    bars_since_open = grouped.cumcount()
    is_open_bar = bars_since_open == 0

    open_bar_low_raw = df["low"].where(is_open_bar)
    open_bar_range_raw = (df["high"] - df["low"]).where(is_open_bar)

    open_bar_low = open_bar_low_raw.groupby(date_key).ffill()
    open_bar_range = open_bar_range_raw.groupby(date_key).ffill()

    return {
        "date_key": date_key,
        "is_open_bar": is_open_bar,
        "bars_since_open": bars_since_open,
        "atr_series": atr_series,
        "prev_session_close": prev_session_close,
        "open_bar_low": open_bar_low,
        "open_bar_range": open_bar_range,
    }


def indicators(df, atr_period, k_ext, max_range_atr, stop_atr_mult, max_hold_bars):
    ctx = _session_context(df, atr_period)

    atr_series = ctx["atr_series"]
    prev_session_close = ctx["prev_session_close"]
    open_bar_low = ctx["open_bar_low"]
    open_bar_range = ctx["open_bar_range"]
    bars_since_open = ctx["bars_since_open"]

    atr_safe = atr_series.replace(0, np.nan)
    gap_ext = (df["close"] - prev_session_close) / atr_safe

    range_limit = max_range_atr * atr_series
    stop_level = open_bar_low - stop_atr_mult * atr_series
    hold_cutoff = pd.Series(float(max_hold_bars), index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr_series,
            "prev_session_close": prev_session_close,
            "gap_ext": gap_ext,
            "open_bar_low": open_bar_low,
            "open_bar_range": open_bar_range,
            "range_limit": range_limit,
            "stop_level": stop_level,
            "bars_since_open": bars_since_open.astype(float),
            "hold_cutoff": hold_cutoff,
            "is_open_bar": ctx["is_open_bar"].astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, k_ext, max_range_atr, stop_atr_mult, max_hold_bars):
    ctx = _session_context(df, atr_period)

    is_open_bar = ctx["is_open_bar"]
    bars_since_open = ctx["bars_since_open"]
    atr_series = ctx["atr_series"]
    prev_session_close = ctx["prev_session_close"]
    open_bar_low = ctx["open_bar_low"]
    open_bar_range = ctx["open_bar_range"]

    atr_safe = atr_series.replace(0, np.nan)
    gap_ext = (df["close"] - prev_session_close) / atr_safe

    valid_context = atr_series.notna() & prev_session_close.notna()

    # --- Entrada: solo en la barra de apertura de la sesion japonesa ---
    entry_condition = (
        is_open_bar
        & valid_context
        & (gap_ext < -k_ext)                                   # apertura exagerada a la baja
        & (df["close"] > df["low"])                             # absorcion: no cierra en minimos
        & (open_bar_range <= max_range_atr * atr_series)         # descarta shocks reales
    )
    entries = entry_condition.fillna(False)

    # --- Salidas ---
    exit_gap_closed = df["close"] >= prev_session_close          # hueco cerrado
    exit_stop = df["low"] < (open_bar_low - stop_atr_mult * atr_series)  # stop bajo la apertura
    exit_max_hold = bars_since_open >= max_hold_bars              # proxy causal de cierre de sesion

    exits = (
        exit_gap_closed.fillna(False)
        | exit_stop.fillna(False)
        | exit_max_hold.fillna(False)
    )

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits