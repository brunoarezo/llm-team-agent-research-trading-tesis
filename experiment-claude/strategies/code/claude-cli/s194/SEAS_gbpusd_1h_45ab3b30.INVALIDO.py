import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),        # ventana (en días) para el ATR diario
    "threshold_mult": (0.2, 1.5, "float"),  # múltiplo de ATR% que debe superar el retorno del lunes
    "stop_atr_mult": (0.5, 3.0, "float"),   # múltiplo de ATR para el stop de protección
}


def _daily_atr_and_monday_return(df, atr_period):
    """Construye, a partir de las barras 1h, una tabla DIARIA con ATR(atr_period)
    y el retorno de lunes, y devuelve ambas series (en %) ya desplazadas un día
    (shift(1)) para que, al mapearlas de vuelta a las barras horarias, el valor
    que cae sobre cualquier barra sea siempre el de un día YA CERRADO."""
    daily = df.resample("D").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    daily = daily.dropna(subset=["close"])

    prev_close = daily["close"].shift(1)
    tr1 = daily["high"] - daily["low"]
    tr2 = (daily["high"] - prev_close).abs()
    tr3 = (daily["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr_abs = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    atr_pct = (atr_abs / daily["close"]) * 100.0

    dow_daily = daily.index.dayofweek
    monday_ret_pct = pd.Series(
        np.where(dow_daily == 0, (daily["close"] / daily["open"] - 1.0) * 100.0, np.nan),
        index=daily.index,
    )

    # Desplazamos un día: el valor de un día solo puede "verse" a partir del día siguiente.
    atr_abs_shift = atr_abs.shift(1)
    atr_pct_shift = atr_pct.shift(1)
    monday_ret_shift = monday_ret_pct.shift(1)

    return atr_abs_shift, atr_pct_shift, monday_ret_shift


def _map_daily_to_hourly(daily_series, day_key, hourly_index):
    mapped = daily_series.reindex(day_key).values
    return pd.Series(mapped, index=hourly_index)


def indicators(df, atr_period, threshold_mult, stop_atr_mult):
    day_key = df.index.normalize()

    atr_abs_shift, atr_pct_shift, monday_ret_shift = _daily_atr_and_monday_return(df, atr_period)

    atr_abs_h = _map_daily_to_hourly(atr_abs_shift, day_key, df.index)
    atr_pct_h = _map_daily_to_hourly(atr_pct_shift, day_key, df.index)
    monday_ret_h = _map_daily_to_hourly(monday_ret_shift, day_key, df.index)

    day_key_s = pd.Series(day_key, index=df.index)
    new_day = (day_key_s != day_key_s.shift(1)).fillna(True)
    dow_hourly = pd.Series(df.index.dayofweek, index=df.index)

    is_tuesday_open = (dow_hourly == 1) & new_day

    entry_condition = (
        is_tuesday_open
        & monday_ret_h.notna()
        & atr_pct_h.notna()
        & (monday_ret_h < 0)
        & (monday_ret_h.abs() > threshold_mult * atr_pct_h)
    )

    entry_price_raw = pd.Series(np.where(entry_condition, df["open"], np.nan), index=df.index)
    entry_price_ffill = entry_price_raw.groupby(day_key).ffill()

    stop_level = entry_price_ffill - stop_atr_mult * atr_abs_h
    threshold_level_pct = threshold_mult * atr_pct_h

    out = pd.DataFrame(index=df.index)
    out["atr_abs_daily"] = atr_abs_h
    out["atr_pct_daily"] = atr_pct_h
    out["monday_return_pct"] = monday_ret_h
    out["threshold_level_pct"] = threshold_level_pct
    out["entry_price_active"] = entry_price_ffill
    out["stop_level"] = stop_level
    out["new_day"] = new_day.astype(int)
    out["dow"] = dow_hourly
    return out


def generate_signals(df, atr_period, threshold_mult, stop_atr_mult):
    day_key = df.index.normalize()

    atr_abs_shift, atr_pct_shift, monday_ret_shift = _daily_atr_and_monday_return(df, atr_period)

    atr_abs_h = _map_daily_to_hourly(atr_abs_shift, day_key, df.index)
    atr_pct_h = _map_daily_to_hourly(atr_pct_shift, day_key, df.index)
    monday_ret_h = _map_daily_to_hourly(monday_ret_shift, day_key, df.index)

    day_key_s = pd.Series(day_key, index=df.index)
    new_day = (day_key_s != day_key_s.shift(1)).fillna(True)
    dow_hourly = pd.Series(df.index.dayofweek, index=df.index)

    # Entrada: apertura de la primera barra del martes, tras un lunes completo
    # (ya cerrado) con retorno negativo cuya magnitud supera threshold_mult * ATR%.
    entries = (
        (dow_hourly == 1)
        & new_day
        & monday_ret_h.notna()
        & atr_pct_h.notna()
        & (monday_ret_h < 0)
        & (monday_ret_h.abs() > threshold_mult * atr_pct_h)
    )
    entries = entries.fillna(False).astype(bool)

    # Salida por calendario: se detecta de forma causal en la primera barra del
    # miércoles (el primer instante, sin usar información futura, en que se sabe
    # que la sesión del martes ha terminado).
    exit_calendar = (dow_hourly == 2) & new_day

    entry_price_raw = pd.Series(np.where(entries, df["open"], np.nan), index=df.index)
    entry_price_ffill = entry_price_raw.groupby(day_key).ffill()

    stop_level = entry_price_ffill - stop_atr_mult * atr_abs_h
    exit_stop = entry_price_ffill.notna() & (df["close"] < stop_level)

    exits = (exit_calendar | exit_stop).fillna(False).astype(bool)

    return entries, exits