import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_weeks": (10, 52, "int"),
    "entry_z": (0.3, 1.8, "float"),
    "tp_z": (0.4, 2.2, "float"),
    "sl_z": (0.6, 3.0, "float"),
    "max_hold_bars": (4, 20, "int"),
}


def indicators(df, lookback_weeks, entry_z, tp_z, sl_z, max_hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    idx = df.index

    # Barra que representa el cierre semanal: última barra de 4h del viernes.
    # Se asume rejilla horaria estándar de FX (00,04,08,12,16,20 UTC); la
    # barra de las 20:00 es la última del día.
    is_signal_bar = pd.Series(
        (idx.dayofweek == 4) & (idx.hour == 20), index=idx
    )

    # Rango alto-bajo de la semana en curso, acumulado solo con barras ya
    # vistas (cummax/cummin dentro de cada semana calendario W-FRI).
    week_period = pd.Series(idx.to_period("W-FRI"), index=idx)
    week_high = high.groupby(week_period).cummax()
    week_low = low.groupby(week_period).cummin()
    weekly_range = (week_high - week_low).replace(0.0, np.nan)
    close_position_in_range = (close - week_low) / weekly_range

    # Retorno semanal: cierre del viernes vs cierre del viernes anterior.
    friday_close_only = close.where(is_signal_bar)
    weekly_close_ffill = friday_close_only.ffill()
    prev_weekly_close = weekly_close_ffill.shift(1)
    weekly_return = weekly_close_ffill / prev_weekly_close - 1.0

    # Desviación típica de retornos semanales sobre las últimas
    # `lookback_weeks` observaciones (solo evaluadas en barras de viernes,
    # usando exclusivamente semanas ya cerradas).
    weekly_return_compact = weekly_return.where(is_signal_bar).dropna()
    min_p = max(4, lookback_weeks // 3)
    rolling_std_compact = weekly_return_compact.rolling(
        lookback_weeks, min_periods=min_p
    ).std()
    rolling_std_weekly = rolling_std_compact.reindex(idx).ffill()

    # Volumen (tics) acumulado del día en curso, y mediana de las últimas
    # 20 sesiones de viernes PREVIAS (shift(1) sobre la serie ya reducida a
    # una observación por viernes, para no incluir la sesión actual).
    day_key = pd.Series(idx.normalize(), index=idx)
    day_volume_cum = volume.groupby(day_key).cumsum()
    friday_volume_compact = day_volume_cum.where(is_signal_bar).dropna()
    median_prev_compact = (
        friday_volume_compact.shift(1).rolling(20, min_periods=5).median()
    )
    median_prev_full = median_prev_compact.reindex(idx).ffill()
    volume_ratio = day_volume_cum / median_prev_full
    volume_filter_ok = volume_ratio <= 2.0

    out = pd.DataFrame(index=idx)
    out["is_signal_bar"] = is_signal_bar
    out["week_high"] = week_high
    out["week_low"] = week_low
    out["close_position_in_range"] = close_position_in_range
    out["weekly_return"] = weekly_return
    out["rolling_std_weekly"] = rolling_std_weekly
    out["day_volume_cum"] = day_volume_cum
    out["volume_ratio"] = volume_ratio
    out["volume_filter_ok"] = volume_filter_ok
    # Umbral de entrada explícito, útil para depurar el disparo de señales.
    out["entry_threshold_return"] = -entry_z * rolling_std_weekly
    return out


def generate_signals(df, lookback_weeks, entry_z, tp_z, sl_z, max_hold_bars):
    ind = indicators(df, lookback_weeks, entry_z, tp_z, sl_z, max_hold_bars)

    close_pos_ok = ind["close_position_in_range"] < (1.0 / 3.0)
    return_ok = ind["weekly_return"] < (-entry_z * ind["rolling_std_weekly"])
    std_valid = ind["rolling_std_weekly"].notna() & (ind["rolling_std_weekly"] > 0)

    raw_entry_cond = (
        ind["is_signal_bar"]
        & return_ok
        & close_pos_ok
        & ind["volume_filter_ok"]
        & std_valid
    ).fillna(False)

    close_arr = df["close"].to_numpy()
    std_arr = ind["rolling_std_weekly"].to_numpy()
    raw_entry_arr = raw_entry_cond.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_std = 0.0
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            price = close_arr[i]
            tp_hit = price >= entry_price * (1.0 + tp_z * entry_std)
            sl_hit = price <= entry_price * (1.0 - sl_z * entry_std)
            time_hit = bars_in_trade >= max_hold_bars
            if tp_hit or sl_hit or time_hit:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if raw_entry_arr[i] and not np.isnan(std_arr[i]) and std_arr[i] > 0:
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_std = std_arr[i]
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s