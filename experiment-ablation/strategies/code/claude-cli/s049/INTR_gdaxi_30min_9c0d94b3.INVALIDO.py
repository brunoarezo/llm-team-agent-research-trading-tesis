import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "g_min": (0.05, 1.0, "float"),
    "g_max": (0.5, 3.0, "float"),
    "k_absorcion": (0.0, 0.6, "float"),
    "s": (0.5, 4.0, "float"),
}

# Estructura horaria de la subasta de Xetra: apertura del efectivo alemán
# y última barra de 30min antes del cierre del efectivo (17:30). Son
# constantes de calendario, no parámetros optimizables: no dependen de
# ningún dato futuro, solo de la hora de reloj de cada barra.
_CASH_OPEN_TIME = pd.Timestamp("09:00").time()
_LAST_BAR_TIME = pd.Timestamp("17:00").time()
_ATR_PERIOD = 14


def _true_range(high, low, close):
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _daily_atr_prev(df):
    # ATR(14) diario, pero desplazado un día completo: cada barra intradía
    # del día D recibe el ATR calculado con información hasta el cierre de
    # D-1. Nunca se usa el high/low del propio día D, que aún no se conoce
    # por completo en las primeras barras de la sesión.
    daily = df.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}
    ).dropna()
    tr = _true_range(daily["high"], daily["low"], daily["close"])
    atr_daily = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()
    atr_daily_prev = atr_daily.shift(1)
    atr_daily_prev = atr_daily_prev.reindex(df.index.normalize())
    atr_daily_prev.index = df.index
    atr_daily_prev = atr_daily_prev.ffill()
    return atr_daily_prev


def indicators(df, g_min, g_max, k_absorcion, s):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    # Hueco: rendimiento entre el cierre de la última barra antes de la
    # apertura del efectivo alemán y la apertura de la primera barra del
    # efectivo. close.shift(1) es siempre la barra anterior, nunca futura.
    prev_close = close.shift(1)
    gap = (open_ - prev_close) / prev_close

    atr_daily_prev = _daily_atr_prev(df)
    gap_norm = gap / atr_daily_prev

    tr30 = _true_range(high, low, close)
    atr30 = tr30.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    # Flags estructurales por hora de reloj: no requieren mirar barras
    # futuras, solo la hora de la propia barra.
    times = df.index.time
    is_cash_open = pd.Series(times == _CASH_OPEN_TIME, index=df.index)
    is_last_bar = pd.Series(times == _LAST_BAR_TIME, index=df.index)

    rng = high - low
    close_position = pd.Series(
        np.where(rng > 0, (close - low) / rng, 1.0), index=df.index
    )

    out = pd.DataFrame(
        {
            "gap": gap,
            "gap_norm": gap_norm,
            "atr_daily_prev": atr_daily_prev,
            "atr30": atr30,
            "close_position": close_position,
            "prev_close": prev_close,
            "is_cash_open": is_cash_open,
            "is_last_bar": is_last_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, g_min, g_max, k_absorcion, s):
    ind = indicators(df, g_min, g_max, k_absorcion, s)

    close = df["close"]
    is_cash_open = ind["is_cash_open"]
    is_last_bar = ind["is_last_bar"]
    gap_norm = ind["gap_norm"]
    close_position = ind["close_position"]
    prev_close = ind["prev_close"]
    atr30 = ind["atr30"]

    gap_mag = gap_norm.abs()

    # Entrada solo en la primera barra de la sesión de efectivo, tras un
    # hueco bajista de magnitud moderada (ni ruido ni choque informativo),
    # y con la primera barra mostrando ya absorción del desequilibrio
    # (no cierra en su mínimo).
    entries = (
        is_cash_open
        & (gap_norm < 0)
        & (gap_mag >= g_min)
        & (gap_mag <= g_max)
        & (close_position > k_absorcion)
    )
    entries = entries.fillna(False)

    # Identificador de sesión: se incrementa en cada apertura del efectivo.
    # Agrupar por este id y usar ffill dentro del grupo es causal: solo
    # arrastra hacia adelante valores fijados en barras pasadas de la
    # misma sesión, nunca de barras futuras.
    session_id = is_cash_open.cumsum()

    target_level = prev_close.where(entries).groupby(session_id).ffill()
    entry_price = close.where(entries).groupby(session_id).ffill()
    atr30_entry = atr30.where(entries).groupby(session_id).ffill()

    stop_level = entry_price - s * atr30_entry

    hit_target = target_level.notna() & (close >= target_level)
    hit_stop = stop_level.notna() & (close <= stop_level)

    # No evaluar objetivo/stop en la propia barra de entrada, solo en las
    # barras posteriores dentro de la misma sesión.
    exits = (~entries) & (hit_target | hit_stop)
    # Cierre forzoso en la última barra antes del cierre del efectivo,
    # determinado únicamente por la hora de reloj de la barra.
    exits = exits | is_last_bar
    exits = exits.fillna(False)

    return entries, exits