import pandas as pd

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "atr_lookback_days": (20, 120, "int"),
    "atr_percentile": (60.0, 99.0, "float"),
    "ret_threshold": (-1.0, 1.0, "float"),
    "stop_atr_mult": (0.5, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _compute_state(df, atr_period, atr_lookback_days, atr_percentile, ret_threshold, stop_atr_mult):
    dates = df.index.normalize()

    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_threshold = atr.rolling(f"{int(atr_lookback_days)}D", min_periods=atr_period).quantile(
        atr_percentile / 100.0
    )

    daily_last_close = df["close"].resample("1D").last().dropna()
    prev_close_by_date = daily_last_close.shift(1)
    prev_close = pd.Series(dates.map(prev_close_by_date), index=df.index)

    cum_return_pct = (df["close"] - prev_close) / prev_close * 100.0

    day_pos = df.groupby(dates).cumcount()
    day_size = df.groupby(dates)["close"].transform("size")
    is_first_bar = day_pos == 0
    is_last_bar = day_pos == (day_size - 1)

    weekday_ok = pd.Series(df.index.dayofweek, index=df.index).isin([0, 1])
    retroceso = df["close"] < df["open"]

    entries = (
        is_first_bar
        & weekday_ok
        & retroceso
        & (cum_return_pct < ret_threshold)
        & (atr <= atr_threshold)
    ).fillna(False)

    entry_price_by_day = df["close"].where(entries).groupby(dates).transform("first")
    atr_entry_by_day = atr.where(entries).groupby(dates).transform("first")
    stop_price = entry_price_by_day - stop_atr_mult * atr_entry_by_day

    stop_hit_raw = (df["low"] <= stop_price) & entry_price_by_day.notna() & (day_pos > 0)
    stop_hit_cum = stop_hit_raw.groupby(dates).cumsum()
    first_stop_hit = stop_hit_raw & (stop_hit_cum == 1)

    normal_exit = is_last_bar & entry_price_by_day.notna()

    exits = (first_stop_hit | normal_exit).fillna(False)

    return {
        "atr": atr,
        "atr_threshold": atr_threshold,
        "cum_return_pct": cum_return_pct,
        "stop_price": stop_price,
        "entries": entries,
        "exits": exits,
    }


def indicators(df, atr_period, atr_lookback_days, atr_percentile, ret_threshold, stop_atr_mult):
    state = _compute_state(
        df, atr_period, atr_lookback_days, atr_percentile, ret_threshold, stop_atr_mult
    )
    return pd.DataFrame(
        {
            "atr": state["atr"],
            "atr_threshold": state["atr_threshold"],
            "cum_return_pct": state["cum_return_pct"],
            "stop_price": state["stop_price"],
        },
        index=df.index,
    )


def generate_signals(df, atr_period, atr_lookback_days, atr_percentile, ret_threshold, stop_atr_mult):
    state = _compute_state(
        df, atr_period, atr_lookback_days, atr_percentile, ret_threshold, stop_atr_mult
    )
    return state["entries"], state["exits"]