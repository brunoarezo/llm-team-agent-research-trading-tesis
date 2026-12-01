import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_cierre": (0.1, 0.5, "float"),
    "vol_max": (1.0, 3.0, "float"),
    "hold_bars": (2, 18, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "lookback_weeks": (10, 52, "int"),
}


def _map_week_to_bars(week_series, week_key, bar_index):
    mapped = week_series.reindex(week_key)
    mapped.index = bar_index
    return mapped


def indicators(df, pos_cierre, vol_max, hold_bars, stop_atr, lookback_weeks):
    idx = df.index
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Lunes 00:00 de la semana ISO a la que pertenece cada barra de 4h.
    week_key = idx.normalize() - pd.to_timedelta(idx.dayofweek, unit="D")

    # Primera barra de cada semana (bloque de arranque semanal).
    week_key_s = pd.Series(week_key, index=idx)
    first_bar_of_week = week_key_s.ne(week_key_s.shift(1)).astype(int)

    # Agregados semanales (una fila por semana), solo con datos ya cerrados.
    week_close = close.groupby(week_key).last()
    week_high = high.groupby(week_key).max()
    week_low = low.groupby(week_key).min()
    week_range = week_high - week_low

    week_ret = week_close.pct_change()
    week_close_pos = (week_close - week_low) / week_range.replace(0, np.nan)

    # Mediana del rango semanal usando solo semanas anteriores (sin la semana actual).
    week_range_median = week_range.rolling(
        lookback_weeks, min_periods=lookback_weeks
    ).median().shift(1)

    # Desplazamos una semana: lo que se conoce al ARRANCAR la semana W es lo
    # ocurrido en la semana W-1 (retorno, posicion del cierre, rango) y la
    # mediana calculada con semanas anteriores a W-1.
    ret_avail = week_ret.shift(1)
    close_pos_avail = week_close_pos.shift(1)
    range_avail = week_range.shift(1)
    range_median_avail = week_range_median.shift(1)

    week_return_prev = _map_week_to_bars(ret_avail, week_key, idx)
    week_close_pos_prev = _map_week_to_bars(close_pos_avail, week_key, idx)
    week_range_prev = _map_week_to_bars(range_avail, week_key, idx)
    week_range_median_prior = _map_week_to_bars(range_median_avail, week_key, idx)

    # ATR de 20 barras de 4h, calculado con datos ya cerrados (true range causal).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    out = pd.DataFrame(
        {
            "week_return_prev": week_return_prev,
            "week_close_pos_prev": week_close_pos_prev,
            "week_range_prev": week_range_prev,
            "week_range_median_prior": week_range_median_prior,
            "atr20": atr20,
            "first_bar_of_week": first_bar_of_week,
        },
        index=idx,
    )
    return out


def generate_signals(df, pos_cierre, vol_max, hold_bars, stop_atr, lookback_weeks):
    ind = indicators(df, pos_cierre, vol_max, hold_bars, stop_atr, lookback_weeks)

    weak_close = ind["week_close_pos_prev"] < pos_cierre
    neg_return = ind["week_return_prev"] < 0
    vol_ok = ind["week_range_prev"] <= (vol_max * ind["week_range_median_prior"])
    is_first_bar = ind["first_bar_of_week"] == 1

    weekly_condition = weak_close & neg_return & vol_ok & is_first_bar
    raw_entries = weekly_condition.fillna(False).to_numpy()

    close = df["close"].to_numpy()
    # ATR conocido ANTES de la barra de entrada (usa solo barras ya cerradas).
    atr_for_stop = ind["atr20"].shift(1).to_numpy()

    n = len(df)
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    stop_price = -np.inf
    position_end = -1

    for pos in range(n):
        if in_position:
            hit_stop = close[pos] <= stop_price
            if pos >= position_end or hit_stop:
                exits_out[pos] = True
                in_position = False

        if (not in_position) and raw_entries[pos] and (not exits_out[pos]):
            entries_out[pos] = True
            entry_price = close[pos]
            a = atr_for_stop[pos]
            if np.isnan(a):
                stop_price = -np.inf
            else:
                stop_price = entry_price - stop_atr * a
            position_end = min(pos + hold_bars, n - 1)
            in_position = True

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits