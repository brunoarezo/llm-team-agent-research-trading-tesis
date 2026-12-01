import pandas as pd

PARAM_SPACE = {
    "entry_dow": (0, 4, "int"),          # 0=lunes ... 4=viernes (día de entrada, UTC)
    "entry_hour_bucket": (0, 20, "int"),  # hora UTC mínima dentro del día de entrada
    "exit_dow": (0, 4, "int"),            # 0=lunes ... 4=viernes (día de salida programada)
    "trend_win": (5, 30, "int"),          # ventana de la media móvil sobre el cierre
    "hold_cap": (10, 50, "int"),          # nº máximo de barras de 4h en posición
}


def _base_series(df, entry_dow, entry_hour_bucket, exit_dow, trend_win):
    """Calcula, de forma causal (solo con datos ya cerrados), las series
    intermedias compartidas por indicators() y generate_signals()."""
    close = df["close"]

    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    # Media móvil de tendencia, causal (rolling estándar, sin center=True).
    ma_trend = close.rolling(window=trend_win, min_periods=trend_win).mean()

    # Última barra cerrada del viernes: se congela el cierre y la MA de ese
    # instante y se propagan hacia adelante (ffill, nunca bfill) hasta que
    # llegue el siguiente viernes. Es puramente histórico: en cualquier barra
    # posterior solo refleja información ya conocida.
    is_friday = dow == 4.0
    last_friday_close = close.where(is_friday).ffill()
    last_friday_ma = ma_trend.where(is_friday).ffill()

    # Comparaciones con NaN devuelven False en pandas, así que durante el
    # calentamiento (antes del primer viernes con MA completa) no hay señal.
    weak_prev_week = (last_friday_close < last_friday_ma).astype(float)

    is_entry_dow = (dow == float(entry_dow)).astype(float)
    is_exit_dow = (dow == float(exit_dow)).astype(float)
    hour_ok = (hour >= float(entry_hour_bucket)).astype(float)

    return {
        "dow": dow,
        "hour": hour,
        "ma_trend": ma_trend,
        "last_friday_close": last_friday_close,
        "last_friday_ma": last_friday_ma,
        "weak_prev_week": weak_prev_week,
        "is_entry_dow": is_entry_dow,
        "is_exit_dow": is_exit_dow,
        "hour_ok": hour_ok,
    }


def indicators(df, entry_dow, entry_hour_bucket, exit_dow, trend_win, hold_cap):
    s = _base_series(df, entry_dow, entry_hour_bucket, exit_dow, trend_win)
    hold_cap_line = pd.Series(float(hold_cap), index=df.index)

    out = pd.DataFrame(
        {
            "dow": s["dow"],
            "hour": s["hour"],
            "ma_trend": s["ma_trend"],
            "last_friday_close": s["last_friday_close"],
            "last_friday_ma": s["last_friday_ma"],
            "weak_prev_week": s["weak_prev_week"],
            "is_entry_dow": s["is_entry_dow"],
            "is_exit_dow": s["is_exit_dow"],
            "hour_ok": s["hour_ok"],
            "hold_cap": hold_cap_line,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_dow, entry_hour_bucket, exit_dow, trend_win, hold_cap):
    s = _base_series(df, entry_dow, entry_hour_bucket, exit_dow, trend_win)

    date_id = pd.Series(df.index.date, index=df.index)
    prev_date = date_id.shift(1)
    new_day = date_id != prev_date

    # --- Entrada ---
    # Condición base: día de la semana correcto, hora en o después del
    # bucket, y semana previa "débil" (cierre del último viernes por debajo
    # de su media móvil, ya materializado).
    cond_entry = (
        (s["is_entry_dow"] == 1.0)
        & (s["hour_ok"] == 1.0)
        & (s["weak_prev_week"] == 1.0)
    )
    # Nos quedamos solo con la PRIMERA barra de cada día que cumple la
    # condición (evita reentradas repetidas dentro del mismo día).
    prev_cond_entry = cond_entry.shift(1).fillna(False)
    entries = cond_entry & (~prev_cond_entry | new_day)
    entries = entries.fillna(False).astype(bool)

    # --- Barras transcurridas desde la última entrada (causal) ---
    entry_flag = entries.astype(int)
    group_id = entry_flag.cumsum()
    bars_since_entry = group_id.groupby(group_id).cumcount()

    # --- Salida ---
    # Primera barra del día de salida programado...
    cond_exit_dow = s["is_exit_dow"] == 1.0
    prev_cond_exit = cond_exit_dow.shift(1).fillna(False)
    exit_dow_signal = cond_exit_dow & (~prev_cond_exit | new_day)

    # ...o, si aún no ha llegado, forzar el cierre al superar hold_cap barras.
    hold_cap_signal = bars_since_entry > hold_cap

    exits = (exit_dow_signal | hold_cap_signal).fillna(False).astype(bool)

    return entries, exits