import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_thr": (0.3, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "trend_n": (10, 100, "int"),
    "hold_bars": (1, 20, "int"),
    "stop_k": (0.5, 4.0, "float"),
}


def _day_key(df):
    return pd.Index(df.index.normalize(), name="day")


def indicators(df, ret_thr, vol_n, trend_n, hold_bars, stop_k):
    close = df["close"]
    open_ = df["open"]
    day_key = _day_key(df)

    # posición dentro del día y tamaño del día (estructura de calendario, no precio futuro)
    pos_in_day = pd.Series(np.arange(len(df)), index=df.index).groupby(day_key).cumcount()
    day_size = pd.Series(np.ones(len(df)), index=df.index).groupby(day_key).transform("size")
    is_last_bar = (pos_in_day == (day_size - 1)).astype(int)

    # apertura del día y retorno intradía acumulado hasta la barra previa
    day_open = open_.groupby(day_key).transform("first")
    prev_close = close.shift(1)
    intraday_ret = prev_close / day_open - 1.0

    # volatilidad diaria de los retornos de cierre a cierre, usando solo días ya completados
    daily_close = close.resample("D").last().dropna()
    daily_ret = daily_close.pct_change()
    daily_vol = daily_ret.rolling(vol_n, min_periods=vol_n).std().shift(1)
    daily_vol.index = daily_vol.index.normalize()
    daily_vol_mapped = pd.Series(daily_vol.reindex(day_key).values, index=df.index)

    # filtro de tendencia estructural
    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()

    # volatilidad de los retornos de 2h para el stop
    ret_2h = close.pct_change()
    vol_2h = ret_2h.rolling(vol_n, min_periods=vol_n).std()

    out = pd.DataFrame(index=df.index)
    out["is_last_bar"] = is_last_bar
    out["day_open"] = day_open
    out["intraday_ret"] = intraday_ret
    out["daily_vol_mapped"] = daily_vol_mapped
    out["sma_trend"] = sma_trend
    out["vol_2h"] = vol_2h
    return out


def generate_signals(df, ret_thr, vol_n, trend_n, hold_bars, stop_k):
    close = df["close"]
    open_ = df["open"]
    ind = indicators(df, ret_thr, vol_n, trend_n, hold_bars, stop_k)

    is_last_bar = ind["is_last_bar"] == 1
    drop_condition = ind["intraday_ret"] < (-ret_thr * ind["daily_vol_mapped"])
    trend_ok = close > ind["sma_trend"]

    entries = (is_last_bar & drop_condition & trend_ok).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)

    # último índice de entrada visto hasta cada barra (solo pasado, causal)
    last_entry_pos = pd.Series(
        np.where(entries.values, idx_arr, np.nan), index=df.index
    ).ffill()
    has_open_trade = last_entry_pos.notna()

    bars_since_entry = idx_arr - last_entry_pos.values
    time_exit = bars_since_entry >= hold_bars

    entry_price = open_.where(entries).ffill()
    day_open_at_entry = ind["day_open"].where(entries).ffill()
    vol_at_entry = ind["vol_2h"].where(entries).ffill()

    target_exit = close > day_open_at_entry
    stop_level = entry_price * (1.0 - stop_k * vol_at_entry)
    stop_exit = close < stop_level

    exits_raw = pd.Series(time_exit, index=df.index) | target_exit.fillna(False) | stop_exit.fillna(False)
    exits = (exits_raw & has_open_trade).fillna(False)

    return entries, exits