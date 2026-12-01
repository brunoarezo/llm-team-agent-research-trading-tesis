import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 18, "int"),
    "umbral_debilidad": (0.1, 2.0, "float"),
    "atr_period_diario": (5, 30, "int"),
    "atr_period_horario": (5, 30, "int"),
    "stop_atr": (0.5, 5.0, "float"),
}


def _true_range(high, low, close):
    prev_close = close.shift(1)
    r1 = high - low
    r2 = (high - prev_close).abs()
    r3 = (low - prev_close).abs()
    return pd.concat([r1, r2, r3], axis=1).max(axis=1)


def _daily_atr_pct(df, atr_period_diario):
    daily = df.resample("D").agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    daily = daily.dropna(subset=["close"])
    daily_tr = _true_range(daily["high"], daily["low"], daily["close"])
    daily_atr = daily_tr.rolling(atr_period_diario).mean()
    # Se desplaza un día completo: en el día D solo se conoce el ATR calculado
    # con datos hasta el cierre de D-1, nunca con el rango del propio día D.
    daily_atr_shift = daily_atr.shift(1)
    daily_close_shift = daily["close"].shift(1)
    daily_atr_pct = (daily_atr_shift / daily_close_shift) * 100.0
    daily_atr_pct.index = daily_atr_pct.index.normalize()
    return daily_atr_pct


def _broadcast_daily(series_daily, df_index):
    day_key = df_index.normalize()
    mapped = day_key.map(series_daily)
    return pd.Series(mapped, index=df_index)


def indicators(df, hora_entrada, umbral_debilidad, atr_period_diario, atr_period_horario, stop_atr):
    day_key = df.index.normalize()

    day_open = df.groupby(day_key)["open"].transform("first")
    session_return = (df["close"] - day_open) / day_open * 100.0

    daily_atr_pct_daily = _daily_atr_pct(df, atr_period_diario)
    daily_atr_pct = _broadcast_daily(daily_atr_pct_daily, df.index)

    hourly_tr = _true_range(df["high"], df["low"], df["close"])
    hourly_atr = hourly_tr.rolling(atr_period_horario).mean()

    weak_threshold = -umbral_debilidad * daily_atr_pct

    raw_entry_signal = (df.index.hour == hora_entrada) & (session_return < weak_threshold)
    raw_entry_signal = pd.Series(raw_entry_signal, index=df.index)

    entry_close_price = df["close"].where(raw_entry_signal).groupby(day_key).ffill()
    entry_hour_atr = hourly_atr.where(raw_entry_signal).groupby(day_key).ffill()
    stop_level = entry_close_price - stop_atr * entry_hour_atr

    out = pd.DataFrame(index=df.index)
    out["session_return_pct"] = session_return
    out["daily_atr_pct"] = daily_atr_pct
    out["hourly_atr"] = hourly_atr
    out["weak_threshold_pct"] = weak_threshold
    out["stop_level"] = stop_level
    return out


def generate_signals(df, hora_entrada, umbral_debilidad, atr_period_diario, atr_period_horario, stop_atr):
    day_key = df.index.normalize()

    day_open = df.groupby(day_key)["open"].transform("first")
    session_return = (df["close"] - day_open) / day_open * 100.0

    daily_atr_pct_daily = _daily_atr_pct(df, atr_period_diario)
    daily_atr_pct = _broadcast_daily(daily_atr_pct_daily, df.index)

    hourly_tr = _true_range(df["high"], df["low"], df["close"])
    hourly_atr = hourly_tr.rolling(atr_period_horario).mean()

    weak_threshold = -umbral_debilidad * daily_atr_pct

    # Entrada: penúltima barra de la sesión (hora_entrada) tras una sesión
    # netamente en pérdida frente a su propia volatilidad diaria histórica.
    raw_entry_signal = (df.index.hour == hora_entrada) & (session_return < weak_threshold)
    raw_entry_signal = pd.Series(raw_entry_signal, index=df.index).fillna(False)

    entry_active = raw_entry_signal.astype(int).groupby(day_key).cumsum() > 0

    entry_close_price = df["close"].where(raw_entry_signal).groupby(day_key).ffill()
    entry_hour_atr = hourly_atr.where(raw_entry_signal).groupby(day_key).ffill()
    stop_level = entry_close_price - stop_atr * entry_hour_atr

    stop_hit = (df["low"] <= stop_level) & entry_active & (~raw_entry_signal)
    stop_hit = stop_hit.fillna(False)

    # Salida obligatoria: cierre de la última barra de la sesión (la
    # siguiente a la de entrada), sin excepción, más el stop intradía.
    scheduled_exit = (df.index.hour == (hora_entrada + 1)) & entry_active
    scheduled_exit = pd.Series(scheduled_exit, index=df.index).fillna(False)

    entries = raw_entry_signal
    exits = (scheduled_exit | stop_hit).fillna(False)

    return entries, exits