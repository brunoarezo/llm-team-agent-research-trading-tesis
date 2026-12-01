import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 100, "int"),
    "umbral_ret": (0.0, 0.05, "float"),
    "hold_bars": (4, 24, "int"),
}


def _week_structure(df, ma_len):
    close = df["close"]
    ma = close.rolling(window=ma_len, min_periods=ma_len).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    prev_dow = dow.shift(1)
    new_week = dow < prev_dow
    if len(new_week) > 0:
        new_week.iloc[0] = True

    week_id = new_week.cumsum()

    # último close/ma observado de cada semana (usa solo barras de esa semana)
    week_last_close = close.groupby(week_id).transform("last")
    week_last_ma = ma.groupby(week_id).transform("last")

    per_week = pd.DataFrame(
        {"close": week_last_close, "ma": week_last_ma}, index=df.index
    )
    per_week["week_id"] = week_id
    per_week = per_week.groupby("week_id").first()

    # valores de la semana ANTERIOR a cada semana (ninguna barra futura)
    prev1_close = per_week["close"].shift(1)
    prev1_ma = per_week["ma"].shift(1)
    prev2_close = per_week["close"].shift(2)
    prev_ret = prev1_close / prev2_close - 1

    return new_week, week_id, prev1_close, prev1_ma, prev_ret, ma


def indicators(df, ma_len, umbral_ret, hold_bars):
    new_week, week_id, prev1_close, prev1_ma, prev_ret, ma = _week_structure(
        df, ma_len
    )

    prev_close_row = week_id.map(prev1_close)
    prev_ma_row = week_id.map(prev1_ma)
    prev_ret_row = week_id.map(prev_ret)

    trend_ok = (prev_close_row > prev_ma_row).astype(float)
    ret_ok = (prev_ret_row > -umbral_ret).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["prev_week_close"] = prev_close_row
    out["prev_week_ma"] = prev_ma_row
    out["prev_week_ret"] = prev_ret_row
    out["trend_ok"] = trend_ok
    out["ret_ok"] = ret_ok
    out["new_week"] = new_week.astype(float)
    return out


def generate_signals(df, ma_len, umbral_ret, hold_bars):
    close = df["close"]
    new_week, week_id, prev1_close, prev1_ma, prev_ret, ma = _week_structure(
        df, ma_len
    )

    prev_close_row = week_id.map(prev1_close)
    prev_ma_row = week_id.map(prev1_ma)
    prev_ret_row = week_id.map(prev_ret)

    condition = (
        (prev_close_row > prev_ma_row)
        & (prev_ret_row > -umbral_ret)
        & prev_close_row.notna()
        & prev_ma_row.notna()
        & prev_ret_row.notna()
    )

    entries = new_week & condition
    entries = entries.fillna(False)

    n = len(df)
    positions = np.arange(n)
    entry_positions = pd.Series(
        np.where(entries.values, positions, np.nan), index=df.index
    )
    last_entry_pos = entry_positions.ffill()
    bars_since_entry = pd.Series(positions, index=df.index) - last_entry_pos
    has_entry = last_entry_pos.notna()

    hold_exit = has_entry & (bars_since_entry >= hold_bars)
    ma_exit = has_entry & (bars_since_entry >= 1) & (close < ma)

    exits = (hold_exit | ma_exit).fillna(False)

    return entries, exits