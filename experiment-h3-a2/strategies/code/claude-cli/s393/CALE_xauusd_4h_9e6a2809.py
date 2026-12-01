import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "dia_entrada_2": (0, 4, "int"),
    "ma_tendencia": (20, 150, "int"),
    "hold_bars": (2, 14, "int"),
}


def indicators(df, dia_entrada, dia_entrada_2, ma_tendencia, hold_bars):
    close = df["close"]

    ma = close.rolling(ma_tendencia).mean()

    dow = df.index.to_series(index=df.index).dt.dayofweek

    is_first_bar_of_day = dow.ne(dow.shift(1))
    is_first_bar_of_day.iloc[0] = True

    daily_close = close.groupby(df.index.date).last()
    daily_close.index = pd.to_datetime(daily_close.index)
    daily_ret = daily_close.pct_change()

    prev_day_date = pd.Series(df.index.date, index=df.index)
    prev_day_date_shifted = prev_day_date.shift(1)
    group_change = prev_day_date != prev_day_date_shifted

    day_of_date = pd.Series(pd.to_datetime(df.index.date), index=df.index)
    prev_trading_day = day_of_date.where(group_change).ffill()
    # retorno del dia anterior al dia actual de cada barra: para cada fecha
    # calendario de la barra, buscamos el retorno diario de la fecha previa
    # distinta (ya cerrada)
    bar_date = pd.Series(pd.to_datetime(df.index.date), index=df.index)
    unique_dates = pd.to_datetime(sorted(set(df.index.date)))
    prev_date_map = pd.Series(unique_dates, index=unique_dates).shift(1)
    bar_prev_date = bar_date.map(prev_date_map)
    prev_day_return = bar_prev_date.map(daily_ret)

    out = pd.DataFrame(index=df.index)
    out["ma_tendencia"] = ma
    out["dow"] = dow
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(int)
    out["prev_day_return"] = prev_day_return
    out["close_above_ma"] = (close > ma).astype(int)
    return out


def generate_signals(df, dia_entrada, dia_entrada_2, ma_tendencia, hold_bars):
    close = df["close"]
    ind = indicators(df, dia_entrada, dia_entrada_2, ma_tendencia, hold_bars)

    dow = ind["dow"]
    is_first_bar = ind["is_first_bar_of_day"].astype(bool)
    prev_day_return = ind["prev_day_return"]
    close_above_ma = ind["close_above_ma"].astype(bool)

    target_day = dow.eq(dia_entrada) | dow.eq(dia_entrada_2)

    weakness_prior = prev_day_return < 0

    entries = (
        target_day
        & is_first_bar
        & weakness_prior
        & close_above_ma
    ).fillna(False)

    entries = entries.astype(bool)

    exit_idx = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    exit_positions = entry_positions + hold_bars
    valid = exit_positions < n
    exit_positions_valid = exit_positions[valid]
    if len(exit_positions_valid) > 0:
        exit_idx.iloc[exit_positions_valid] = True

    exits = exit_idx

    return entries, exits