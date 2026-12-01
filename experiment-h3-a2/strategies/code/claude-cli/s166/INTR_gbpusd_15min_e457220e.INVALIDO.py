import pandas as pd

PARAM_SPACE = {
    "hora_corte": (9, 13, "int"),
    "hora_salida": (14, 22, "int"),
    "ret_atr": (1.0, 8.0, "float"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_period": (3, 25, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_corte, hora_salida, ret_atr, stop_atr, atr_period):
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    minute = pd.Series(idx.minute, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)
    date = pd.Series(idx.normalize(), index=idx)

    is_friday = dow.eq(4)

    atr = _true_range(df).rolling(atr_period, min_periods=atr_period).mean()

    is_open_bar = hour.eq(8) & minute.eq(0)
    is_cutoff_bar = hour.eq(hora_corte) & minute.eq(0)
    is_exit_bar = hour.eq(hora_salida) & minute.eq(0)

    # retorno de la manana de Londres: close(hora_corte) - close(08:00), solo con barras ya cerradas
    open_close = df["close"].where(is_open_bar & is_friday)
    open_close_known = open_close.groupby(date).ffill()

    cutoff_close = df["close"].where(is_cutoff_bar & is_friday)
    cutoff_close_known = cutoff_close.groupby(date).ffill()

    morning_return = cutoff_close_known - open_close_known

    # volumen acumulado de la ventana 08:00 -> hora_corte, de forma causal (cumsum dentro del dia)
    in_morning_window = is_friday & hour.ge(8) & (hour.lt(hora_corte) | (hour.eq(hora_corte) & minute.eq(0)))
    window_volume_per_bar = df["volume"].where(in_morning_window, 0.0)
    morning_window_volume = window_volume_per_bar.groupby(date).cumsum()

    # un valor por viernes (en la barra de hora_corte) para compararlo con los 8 viernes previos
    friday_window_total = morning_window_volume.where(is_friday & is_cutoff_bar)
    friday_sequence = friday_window_total.dropna()
    prior8_median = friday_sequence.shift(1).rolling(8, min_periods=8).median()
    volume_threshold_prior8 = prior8_median.reindex(idx, method="ffill")

    return pd.DataFrame(
        {
            "atr": atr,
            "morning_return": morning_return,
            "morning_window_volume": morning_window_volume,
            "volume_threshold_prior8": volume_threshold_prior8,
            "is_cutoff_bar": is_cutoff_bar.astype(float),
            "is_exit_bar": is_exit_bar.astype(float),
            "is_friday": is_friday.astype(float),
        },
        index=idx,
    )


def generate_signals(df, hora_corte, hora_salida, ret_atr, stop_atr, atr_period):
    ind = indicators(df, hora_corte, hora_salida, ret_atr, stop_atr, atr_period)

    atr = ind["atr"]
    morning_return = ind["morning_return"]
    morning_window_volume = ind["morning_window_volume"]
    volume_threshold = ind["volume_threshold_prior8"]
    is_cutoff_bar = ind["is_cutoff_bar"] > 0.5
    is_exit_bar = ind["is_exit_bar"] > 0.5
    is_friday = ind["is_friday"] > 0.5

    return_drop_enough = morning_return.lt(0.0) & morning_return.abs().gt(ret_atr * atr)
    volume_confirms = morning_window_volume.gt(volume_threshold)

    cutoff_condition = (
        is_cutoff_bar
        & is_friday
        & return_drop_enough
        & volume_confirms
        & atr.notna()
        & volume_threshold.notna()
    )

    # entrada en la barra siguiente al cierre de la barra de hora_corte
    entries = cutoff_condition.shift(1, fill_value=False)

    date = pd.Series(df.index.normalize(), index=df.index)

    entry_price = df["close"].where(entries)
    entry_price_running = entry_price.groupby(date).ffill()

    entry_atr = atr.where(entries)
    entry_atr_running = entry_atr.groupby(date).ffill()

    stop_price = entry_price_running - stop_atr * entry_atr_running
    stop_hit = entry_price_running.notna() & df["close"].le(stop_price)

    exits_scheduled = is_exit_bar & is_friday
    exits = exits_scheduled | stop_hit

    return entries.fillna(False), exits.fillna(False)