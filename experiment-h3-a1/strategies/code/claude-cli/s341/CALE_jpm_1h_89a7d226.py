import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (10, 60, "int"),
    "take_atr": (0.5, 4.0, "float"),
    "dow_mode": (0, 2, "int"),
}


def _session_prev_close_high_low(df):
    # Una sola sesión regular por día (1h timeframe): usamos resample diario
    # para obtener close/high/low de la "sesión previa" sin look-ahead.
    dates = df.index.normalize()
    daily_close = df.groupby(dates)["close"].last()
    daily_high = df.groupby(dates)["high"].max()
    daily_low = df.groupby(dates)["low"].min()

    prev_close = daily_close.shift(1)
    prev_high = daily_high.shift(1)
    prev_low = daily_low.shift(1)

    prev_close_map = prev_close.reindex(dates).to_numpy()
    prev_high_map = prev_high.reindex(dates).to_numpy()
    prev_low_map = prev_low.reindex(dates).to_numpy()
    daily_close_map = daily_close.reindex(dates).to_numpy()

    return (
        pd.Series(prev_close_map, index=df.index),
        pd.Series(prev_high_map, index=df.index),
        pd.Series(prev_low_map, index=df.index),
        daily_close.shift(1),
        dates,
    )


def indicators(df, trend_len, take_atr, dow_mode):
    prev_close, prev_high, prev_low, daily_close_prev, dates = _session_prev_close_high_low(df)

    prev_return = prev_close / prev_close.shift_fallback if False else None
    # retorno de la sesion previa vs la sesion anterior a esa (cierre_prev/cierre_prev_prev - 1)
    daily_close = df.groupby(dates)["close"].last()
    prev_prev_close = daily_close.shift(2).reindex(dates).to_numpy()
    prev_return = pd.Series(prev_close.to_numpy() / prev_prev_close - 1.0, index=df.index)

    prev_range = (prev_high - prev_low).replace(0, np.nan)
    prev_close_pos = (prev_close - prev_low) / prev_range

    sma_daily = daily_close.rolling(trend_len, min_periods=trend_len).mean()
    prev_sma = sma_daily.shift(1).reindex(dates).to_numpy()
    prev_sma = pd.Series(prev_sma, index=df.index)

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    dow = df.index.dayofweek
    is_first_bar_of_day = pd.Series(dates, index=df.index).ne(pd.Series(dates, index=df.index).shift(1))
    is_first_bar_of_day.iloc[0] = True

    out = pd.DataFrame(index=df.index)
    out["prev_close"] = prev_close
    out["prev_high"] = prev_high
    out["prev_low"] = prev_low
    out["prev_return"] = prev_return
    out["prev_close_pos"] = prev_close_pos
    out["prev_sma_daily"] = prev_sma
    out["atr14"] = atr
    out["dow"] = dow
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(bool)
    out["is_last_bar_of_day"] = (~is_first_bar_of_day.shift(-1, fill_value=False)).astype(bool) if False else None
    # calcular ultima barra del dia sin usar shift(-1): comparamos con siguiente dow-date
    next_date = pd.Series(dates, index=df.index).shift(-1)
    out["is_last_bar_of_day"] = None
    return out


def generate_signals(df, trend_len, take_atr, dow_mode):
    dates = df.index.normalize()
    daily_close = df.groupby(dates)["close"].last()
    daily_high = df.groupby(dates)["high"].max()
    daily_low = df.groupby(dates)["low"].min()

    prev_close_d = daily_close.shift(1)
    prev_high_d = daily_high.shift(1)
    prev_low_d = daily_low.shift(1)
    prev_prev_close_d = daily_close.shift(2)
    sma_daily = daily_close.rolling(trend_len, min_periods=trend_len).mean()
    prev_sma_d = sma_daily.shift(1)

    date_index = pd.Index(dates)
    prev_close = pd.Series(prev_close_d.reindex(date_index).to_numpy(), index=df.index)
    prev_high = pd.Series(prev_high_d.reindex(date_index).to_numpy(), index=df.index)
    prev_low = pd.Series(prev_low_d.reindex(date_index).to_numpy(), index=df.index)
    prev_prev_close = pd.Series(prev_prev_close_d.reindex(date_index).to_numpy(), index=df.index)
    prev_sma = pd.Series(prev_sma_d.reindex(date_index).to_numpy(), index=df.index)

    prev_return = prev_close / prev_prev_close - 1.0
    prev_range = (prev_high - prev_low)
    prev_range_safe = prev_range.where(prev_range > 0, np.nan)
    prev_close_pos = (prev_close - prev_low) / prev_range_safe

    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - df["close"].shift(1)).abs()
    tr3 = (df["low"] - df["close"].shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    dow_series = pd.Series(df.index.dayofweek, index=df.index)

    if dow_mode == 0:
        dow_set = {1, 2}          # martes, miércoles
    elif dow_mode == 1:
        dow_set = {1, 2, 3}       # martes, miércoles, jueves
    else:
        dow_set = {2, 3}          # miércoles, jueves

    is_target_dow = dow_series.isin(dow_set)

    date_series = pd.Series(dates, index=df.index)
    is_first_bar_of_day = date_series.ne(date_series.shift(1))
    is_first_bar_of_day.iloc[0] = True

    weak_prior_close = prev_return < 0
    lower_third = prev_close_pos < (1.0 / 3.0)
    above_trend = prev_close > prev_sma

    entry_condition = (
        is_target_dow
        & is_first_bar_of_day
        & weak_prior_close
        & lower_third
        & above_trend
        & prev_return.notna()
        & prev_close_pos.notna()
        & prev_sma.notna()
    )

    entries = entry_condition.fillna(False)

    # salida: ultima barra de la sesion (siguiente barra pertenece a otro dia, o es la ultima fila)
    next_date = date_series.shift(-1)
    is_last_bar_of_day = (next_date != date_series) | next_date.isna()
    is_last_bar_of_day.iloc[-1] = True

    # salida por take profit intradía: necesitamos rastrear la posición abierta
    n = len(df)
    entries_arr = entries.to_numpy()
    is_last_arr = is_last_bar_of_day.to_numpy()
    close_arr = df["close"].to_numpy()
    atr_arr = atr.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_pos = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_pos:
            target_hit = (not np.isnan(entry_atr)) and (close_arr[i] - entry_price) >= take_atr * entry_atr
            if target_hit or is_last_arr[i]:
                exits_arr[i] = True
                in_pos = False
        if (not in_pos) and entries_arr[i]:
            in_pos = True
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]
            # si la propia barra de entrada es la última del día, salir ahí mismo
            if is_last_arr[i]:
                exits_arr[i] = True
                in_pos = False

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits