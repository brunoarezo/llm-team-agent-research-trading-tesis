import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (10, 50, "int"),
    "atr_period": (5, 40, "int"),
    "tp_mult": (0.5, 3.0, "float"),
    "sl_mult": (0.5, 3.5, "float"),
}


def _week_features(df, m, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    idx = df.index

    # Detecta el inicio de semana como el primer bar tras un hueco temporal
    # (fin de semana), sin depender de convenciones ISO que desalinean
    # domingo/lunes.
    time_diff = idx.to_series().diff()
    is_week_start = (time_diff > pd.Timedelta(hours=6)).fillna(False)

    sma = close.rolling(window=m, min_periods=m).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Precio de cierre del último viernes = close de la barra inmediatamente
    # anterior al hueco de fin de semana (shift(1), solo pasado).
    friday_close_at_start = prev_close.where(is_week_start)
    friday_close_two_back = friday_close_at_start.ffill().shift(1)
    weekly_return_prev = friday_close_at_start - friday_close_two_back

    return is_week_start, sma, atr, weekly_return_prev


def indicators(df, m, atr_period, tp_mult, sl_mult):
    close = df["close"]
    is_week_start, sma, atr, weekly_return_prev = _week_features(df, m, atr_period)

    entry_cond = (is_week_start & (weekly_return_prev < 0) & (close < sma)).fillna(False)

    entry_price = close.where(entry_cond).ffill()
    atr_entry = atr.where(entry_cond).ffill()
    dist_atr = (close - entry_price) / atr_entry.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "sma": sma,
            "atr": atr,
            "weekly_return_prev": weekly_return_prev,
            "entry_price": entry_price,
            "atr_entry": atr_entry,
            "dist_atr": dist_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, m, atr_period, tp_mult, sl_mult):
    close = df["close"]
    idx = df.index

    is_week_start, sma, atr, weekly_return_prev = _week_features(df, m, atr_period)

    entries = (is_week_start & (weekly_return_prev < 0) & (close < sma)).fillna(False)

    entry_price = close.where(entries).ffill()
    atr_entry = atr.where(entries).ffill()

    weekday = idx.dayofweek
    hour = idx.hour
    exit_time = pd.Series((weekday == 2) & (hour == 20), index=idx)

    tp_level = entry_price + tp_mult * atr_entry
    sl_level = entry_price - sl_mult * atr_entry

    exit_tp = close >= tp_level
    exit_sl = close <= sl_level

    exits = (exit_time | exit_tp | exit_sl).fillna(False)
    entries = entries.fillna(False)

    return entries, exits