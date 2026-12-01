import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (12, 22, "int"),
    "umbral_ret": (0.2, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "tol_recuperacion": (0.0, 1.0, "float"),
}


def indicators(df, hora_entrada, umbral_ret, atr_n, tol_recuperacion):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    date_key = pd.Series(df.index.date, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    day_open = open_.groupby(date_key).transform("first")

    daily_close = close.groupby(date_key).last()
    daily_close_prev = daily_close.shift(1)
    thu_close_map = date_key.map(daily_close_prev)

    is_friday = dow == 4
    thu_close_on_friday = thu_close_map.where(is_friday)
    thu_close_level = thu_close_on_friday.ffill()

    atr_safe = atr.replace(0, np.nan)
    fri_disp_atr = (close - day_open) / atr_safe
    recovery_gap_atr = (close - thu_close_level) / atr_safe

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["dow"] = dow
    out["hour"] = hour
    out["day_open"] = day_open
    out["thu_close_level"] = thu_close_level
    out["fri_disp_atr"] = fri_disp_atr
    out["recovery_gap_atr"] = recovery_gap_atr
    return out


def generate_signals(df, hora_entrada, umbral_ret, atr_n, tol_recuperacion):
    ind = indicators(df, hora_entrada, umbral_ret, atr_n, tol_recuperacion)
    date_key = pd.Series(df.index.date, index=df.index)
    dow = ind["dow"]
    hour = ind["hour"]

    is_friday = dow == 4
    late_friday = is_friday & (hour >= hora_entrada)

    condition = (
        late_friday
        & ind["fri_disp_atr"].notna()
        & (ind["fri_disp_atr"] < -umbral_ret)
    )

    cum_count = condition.groupby(date_key).cumsum()
    entries = condition & (cum_count == 1)

    is_monday = dow == 0
    row_pos = pd.Series(np.arange(len(df)), index=df.index)
    day_cumcount = row_pos.groupby(date_key).cumcount()
    monday_open_bar = is_monday & (day_cumcount == 0)

    recovered = ind["recovery_gap_atr"].notna() & (
        ind["recovery_gap_atr"] >= tol_recuperacion
    )

    exits = monday_open_bar | recovered

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits