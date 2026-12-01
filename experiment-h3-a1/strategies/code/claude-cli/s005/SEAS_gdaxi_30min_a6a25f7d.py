import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_period": (50, 400, "int"),
    "stop_loss_pct": (0.4, 3.0, "float"),
    "exit_hour": (13, 19, "int"),
    "regime_margin_pct": (-1.0, 1.0, "float"),
}


def _daily_labels(df):
    # Fecha normalizada (sin hora) usada para agrupar barras por sesión.
    return pd.Series(df.index.normalize(), index=df.index)


def indicators(df, ma_period, stop_loss_pct, exit_hour, regime_margin_pct):
    close = df["close"]
    day_labels = _daily_labels(df)

    ma = close.rolling(ma_period, min_periods=ma_period).mean()

    # Orden de la barra dentro de su sesión (0 = primera barra del día).
    rank_in_day = df.groupby(day_labels).cumcount()

    # Cierre y media del último bar de cada sesión, desplazados una sesión
    # (solo usa sesiones pasadas -> causal).
    daily_last_close = close.groupby(day_labels).last()
    daily_last_ma = ma.groupby(day_labels).last()
    prev_session_close = daily_last_close.shift(1)
    prev_session_ma = daily_last_ma.shift(1)

    prev_close_for_bar = day_labels.map(prev_session_close)
    prev_ma_for_bar = day_labels.map(prev_session_ma)

    regime_gap_pct = (prev_close_for_bar / prev_ma_for_bar - 1.0) * 100.0
    regime_threshold_pct = pd.Series(regime_margin_pct, index=df.index)

    dist_close_to_ma_pct = (close / ma - 1.0) * 100.0

    is_monday = pd.Series(df.index.dayofweek == 0, index=df.index)
    bar_hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["rank_in_day"] = rank_in_day
    out["prev_close_for_bar"] = prev_close_for_bar
    out["prev_ma_for_bar"] = prev_ma_for_bar
    out["regime_gap_pct"] = regime_gap_pct
    out["regime_threshold_pct"] = regime_threshold_pct
    out["dist_close_to_ma_pct"] = dist_close_to_ma_pct
    out["is_monday"] = is_monday.astype(float)
    out["bar_hour"] = bar_hour.astype(float)
    out["stop_loss_pct"] = stop_loss_pct
    out["exit_hour"] = float(exit_hour)
    return out


def generate_signals(df, ma_period, stop_loss_pct, exit_hour, regime_margin_pct):
    close = df["close"]
    day_labels = _daily_labels(df)

    ma = close.rolling(ma_period, min_periods=ma_period).mean()
    rank_in_day = df.groupby(day_labels).cumcount()

    daily_last_close = close.groupby(day_labels).last()
    daily_last_ma = ma.groupby(day_labels).last()
    prev_session_close = daily_last_close.shift(1)
    prev_session_ma = daily_last_ma.shift(1)

    prev_close_for_bar = day_labels.map(prev_session_close)
    prev_ma_for_bar = day_labels.map(prev_session_ma)

    is_monday = pd.Series(df.index.dayofweek == 0, index=df.index)

    # Filtro de régimen: el cierre de la sesión previa (viernes, salvo festivo)
    # debe superar la media móvil por al menos regime_margin_pct.
    regime_ok = prev_close_for_bar > (prev_ma_for_bar * (1.0 + regime_margin_pct / 100.0))
    regime_ok = regime_ok.fillna(False)

    # Entrada: primera barra disponible de cada lunes, si pasa el filtro de régimen.
    entries = is_monday & (rank_in_day == 0) & regime_ok

    # Precio de entrada propagado (solo hacia adelante, dentro del mismo día)
    # para poder vigilar el stop de forma causal.
    entry_price_raw = close.where(entries)
    entry_price_ffill = entry_price_raw.groupby(day_labels).ffill()

    has_open_trade_today = entry_price_ffill.notna()
    drawdown_pct = (close / entry_price_ffill - 1.0) * 100.0
    stop_hit = has_open_trade_today & (drawdown_pct <= -stop_loss_pct)

    # Salida programada: barra de las exit_hour:00 del mismo lunes.
    scheduled_exit = is_monday & (df.index.hour == exit_hour) & (df.index.minute == 0)

    exits = (scheduled_exit | stop_hit) & has_open_trade_today

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits