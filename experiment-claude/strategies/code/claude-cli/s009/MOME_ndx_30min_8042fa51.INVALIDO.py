import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "trend_len": (10, 100, "int"),
    "entry_window": (2, 10, "int"),
    "k_atr": (0.1, 1.5, "float"),
    "trail_atr": (0.2, 2.0, "float"),
}


def _compute(df, atr_len, trend_len, entry_window, k_atr, trail_atr):
    close = df["close"]
    open_ = df["open"]

    # id de sesion (fecha) por barra, sin usar informacion futura
    day_id = pd.Series(df.index.normalize(), index=df.index)

    # --- reconstruccion de barras diarias a partir de las barras de 30min ---
    daily_open = close.groupby(day_id).apply(lambda s: s)  # placeholder no usado
    d_open = open_.groupby(day_id).first()
    d_high = df["high"].groupby(day_id).max()
    d_low = df["low"].groupby(day_id).min()
    d_close = close.groupby(day_id).last()

    prev_d_close = d_close.shift(1)
    tr = pd.concat(
        [
            d_high - d_low,
            (d_high - prev_d_close).abs(),
            (d_low - prev_d_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr.rolling(atr_len, min_periods=atr_len).mean()
    sma_daily = d_close.rolling(trend_len, min_periods=trend_len).mean()
    regime_daily = d_close > sma_daily

    # lo que se "sabe" al abrir el dia D es lo calculado con datos hasta D-1
    atr_for_day = atr_daily.shift(1)
    regime_for_day = regime_daily.shift(1)

    atr_intraday = day_id.map(atr_for_day)
    regime_intraday = day_id.map(regime_for_day)

    # apertura del dia en curso (ya conocida desde la primera barra del dia)
    day_open_intraday = open_.groupby(day_id).transform("first")

    # posicion de la barra dentro del dia y tamano de la sesion
    bar_num = df.groupby(day_id).cumcount()
    day_size = df.groupby(day_id)["close"].transform("size")
    last_bar_flag = (bar_num + 1) == day_size

    dist_atr = (close - day_open_intraday) / atr_intraday

    breakout = close > (day_open_intraday + k_atr * atr_intraday)
    regime_ok = regime_intraday.fillna(False).astype(bool)

    eligible = (bar_num < entry_window) & regime_ok & breakout & atr_intraday.notna()
    eligible_cumsum = eligible.groupby(day_id).cumsum()
    entries = eligible & (eligible_cumsum == 1)

    entry_bar_num = bar_num.where(entries)
    entry_bar_num_day = entry_bar_num.groupby(day_id).transform("max")

    active = entry_bar_num_day.notna() & (bar_num >= entry_bar_num_day)

    close_masked = close.where(active, other=-np.inf)
    running_max_close = close_masked.groupby(day_id).cummax()

    trail_level = running_max_close - trail_atr * atr_intraday

    invalidation = active & (close < day_open_intraday)
    trailing_breach = active & (close < trail_level)
    forced_exit = active & last_bar_flag

    exit_raw = invalidation | trailing_breach | forced_exit
    exit_cumsum = exit_raw.groupby(day_id).cumsum()
    exits = exit_raw & (exit_cumsum == 1)

    running_max_close_clean = running_max_close.replace(-np.inf, np.nan)
    trail_level_clean = trail_level.where(active)

    return {
        "atr": atr_intraday,
        "sma_trend_prev_day": sma_daily.shift(1).reindex(d_close.index).pipe(lambda s: day_id.map(s)),
        "day_open": day_open_intraday,
        "dist_atr": dist_atr,
        "regime_ok": regime_ok.astype(float),
        "bar_num": bar_num.astype(float),
        "running_max_close_since_entry": running_max_close_clean,
        "trail_level": trail_level_clean,
        "entries": entries,
        "exits": exits,
    }


def indicators(df, atr_len, trend_len, entry_window, k_atr, trail_atr):
    vals = _compute(df, atr_len, trend_len, entry_window, k_atr, trail_atr)
    out = pd.DataFrame(
        {
            "atr": vals["atr"],
            "sma_trend_prev_day": vals["sma_trend_prev_day"],
            "day_open": vals["day_open"],
            "dist_atr": vals["dist_atr"],
            "regime_ok": vals["regime_ok"],
            "bar_num": vals["bar_num"],
            "running_max_close_since_entry": vals["running_max_close_since_entry"],
            "trail_level": vals["trail_level"],
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_len, trend_len, entry_window, k_atr, trail_atr):
    vals = _compute(df, atr_len, trend_len, entry_window, k_atr, trail_atr)
    entries = vals["entries"].fillna(False).astype(bool)
    exits = vals["exits"].fillna(False).astype(bool)
    return entries, exits