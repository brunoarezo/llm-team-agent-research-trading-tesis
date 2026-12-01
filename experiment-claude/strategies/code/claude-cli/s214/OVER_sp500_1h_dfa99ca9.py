import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (7, 25, "int"),
    "rango_max": (0.6, 2.5, "float"),
    "ma_reg": (30, 150, "int"),
    "hora_cierre": (15, 16, "int"),
    "hora_salida": (11, 14, "int"),
}


def _session_id(index):
    # Sesión de contado EE.UU. aprox 9:30-16:00. Usamos la fecha del día
    # de mercado en curso (naive respecto a zona horaria: se asume que el
    # índice ya está en hora de mercado EE.UU.). Cualquier barra con hora
    # < 9 se considera parte de la sesión "overnight" del día anterior,
    # pero para identificar sesión diurna basta con agrupar por fecha.
    return index.normalize()


def _daily_atr(df, atr_periodo):
    # Reconstruye barras diarias a partir de las horarias (solo con datos
    # ya cerrados, sin mirar al futuro) y calcula ATR(14)-like sobre ellas.
    day = df.index.normalize()
    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()
    daily_close = df["close"].groupby(day).last()
    daily_prev_close = daily_close.shift(1)

    tr1 = daily_high - daily_low
    tr2 = (daily_high - daily_prev_close).abs()
    tr3 = (daily_low - daily_prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_daily = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    # Reindexa el ATR diario (ya conocido al cierre del día previo) a las
    # barras horarias del día siguiente para no usar el rango del propio
    # día en curso al normalizar su rango.
    atr_shifted = atr_daily.shift(1)
    atr_on_bar = atr_shifted.reindex(day).to_numpy()
    return pd.Series(atr_on_bar, index=df.index)


def indicators(df, atr_periodo, rango_max, ma_reg, hora_cierre, hora_salida):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    hour = df.index.hour
    day = df.index.normalize()

    atr = _daily_atr(df, atr_periodo)

    # Rango acumulado de la sesión diurna en curso (solo barras ya cerradas
    # de ese mismo día, entre apertura de contado y hora_cierre inclusive).
    is_session_bar = (hour >= 9) & (hour <= hora_cierre)
    sess_high = high.where(is_session_bar)
    sess_low = low.where(is_session_bar)

    day_idx = pd.Series(day, index=df.index)
    running_high = sess_high.groupby(day_idx).cummax()
    running_low = sess_low.groupby(day_idx).cummin()
    session_range = running_high - running_low

    session_range_atr = session_range / atr.replace(0, np.nan)

    ma_regimen = close.rolling(ma_reg, min_periods=ma_reg).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["session_range"] = session_range
    out["session_range_atr"] = session_range_atr
    out["ma_regimen"] = ma_regimen
    out["hour"] = hour
    return out


def generate_signals(df, atr_periodo, rango_max, ma_reg, hora_cierre, hora_salida):
    ind = indicators(df, atr_periodo, rango_max, ma_reg, hora_cierre, hora_salida)
    close = df["close"]
    hour = df.index.hour

    is_close_bar = (hour == hora_cierre)
    is_exit_bar = (hour == hora_salida)

    low_stress = ind["session_range_atr"] < rango_max
    trend_ok = close > ind["ma_regimen"]

    valid = (
        ind["session_range_atr"].notna()
        & ind["ma_regimen"].notna()
        & close.notna()
    )

    entries = is_close_bar & low_stress & trend_ok & valid
    exits = is_exit_bar

    entries = pd.Series(entries, index=df.index).fillna(False).astype(bool)
    exits = pd.Series(exits, index=df.index).fillna(False).astype(bool)

    return entries, exits