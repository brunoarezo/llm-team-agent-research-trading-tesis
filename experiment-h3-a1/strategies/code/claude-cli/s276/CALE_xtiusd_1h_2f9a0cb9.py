import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "hora_salida": (0, 23, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_periodo": (5, 30, "int"),
}


def _atr(df, atr_periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / atr_periodo, adjust=False, min_periods=atr_periodo).mean()


def _monday_stats_on_tuesday(df):
    session_date = df.index.normalize()
    daily_high = df["high"].groupby(session_date).max()
    daily_low = df["low"].groupby(session_date).min()
    daily_close = df["close"].groupby(session_date).last()

    monday_mask = daily_high.index.dayofweek == 0
    mon_high = daily_high[monday_mask]
    mon_low = daily_low[monday_mask]
    mon_close = daily_close[monday_mask]
    mon_mid = (mon_high + mon_low) / 2.0

    target_dates = mon_mid.index + pd.Timedelta(days=1)
    mon_mid_by_target = pd.Series(mon_mid.values, index=target_dates)
    mon_close_by_target = pd.Series(mon_close.values, index=target_dates)

    mid_row = session_date.map(mon_mid_by_target)
    close_row = session_date.map(mon_close_by_target)

    return (
        pd.Series(mid_row, index=df.index, dtype=float),
        pd.Series(close_row, index=df.index, dtype=float),
    )


def indicators(df, hora_entrada, hora_salida, stop_atr, atr_periodo):
    atr = _atr(df, atr_periodo)
    monday_mid, monday_close = _monday_stats_on_tuesday(df)

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    iso = df.index.isocalendar()
    week_id = pd.Series(
        iso["year"].to_numpy() * 100 + iso["week"].to_numpy(), index=df.index
    )

    is_entry_hour_tuesday = (weekday == 1) & (hour == hora_entrada)
    weak_monday_start = monday_close < monday_mid
    entry_condition = (is_entry_hour_tuesday & weak_monday_start).fillna(False)

    entry_low = df["low"].where(entry_condition)
    entry_atr = atr.where(entry_condition)
    entry_low_ffill = entry_low.groupby(week_id).ffill()
    entry_atr_ffill = entry_atr.groupby(week_id).ffill()
    stop_price = entry_low_ffill - stop_atr * entry_atr_ffill

    time_exit_flag = ((weekday == 2) & (hour == hora_salida)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["monday_mid"] = monday_mid
    out["monday_close"] = monday_close
    out["weekday"] = weekday
    out["hour"] = hour
    out["entry_condition"] = entry_condition.astype(float)
    out["time_exit_flag"] = time_exit_flag
    out["stop_price"] = stop_price
    return out


def generate_signals(df, hora_entrada, hora_salida, stop_atr, atr_periodo):
    ind = indicators(df, hora_entrada, hora_salida, stop_atr, atr_periodo)

    entries = ind["entry_condition"].astype(bool)
    time_exit = ind["time_exit_flag"].astype(bool)
    stop_exit = (df["low"] < ind["stop_price"]).fillna(False)

    exits = (time_exit | stop_exit).fillna(False)
    entries = entries.fillna(False)

    return entries, exits