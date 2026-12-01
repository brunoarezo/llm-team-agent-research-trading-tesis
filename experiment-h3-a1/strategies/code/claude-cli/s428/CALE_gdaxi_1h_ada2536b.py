import pandas as pd
import numpy as np

PARAM_SPACE = {
    "week_ret_thresh": (-0.05, 1.0, "float"),
    "hold_bars": (1, 10, "int"),
    "vol_len": (30, 300, "int"),
    "vol_cap": (1.0, 4.0, "float"),
    "gap_take": (0.001, 0.03, "float"),
}


def indicators(df, week_ret_thresh, hold_bars, vol_len, vol_cap, gap_take):
    close = df["close"]
    open_ = df["open"]

    # Volatilidad realizada (solo pasado) y su mediana histórica expansiva.
    ret = close.pct_change()
    vol = ret.rolling(vol_len, min_periods=vol_len).std()
    vol_med = vol.expanding(min_periods=vol_len).median()
    vol_ratio = vol / vol_med

    # Retorno acumulado de la semana en curso, desde la primera barra de la
    # semana hasta la barra actual (siempre backward-looking: la primera
    # barra de la semana ocurre antes o es igual a la barra actual).
    iso = df.index.isocalendar()
    week_id = iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)
    week_id = pd.Series(week_id.values, index=df.index)
    week_start_close = close.groupby(week_id).transform("first")
    week_ret = close / week_start_close - 1.0

    # Hueco overnight informativo (solo usa el cierre anterior, shift(1)).
    overnight_gap = open_ / close.shift(1) - 1.0

    out = pd.DataFrame(
        {
            "week_ret": week_ret,
            "vol": vol,
            "vol_med": vol_med,
            "vol_ratio": vol_ratio,
            "overnight_gap": overnight_gap,
        },
        index=df.index,
    )
    return out


def generate_signals(df, week_ret_thresh, hold_bars, vol_len, vol_cap, gap_take):
    ind = indicators(df, week_ret_thresh, hold_bars, vol_len, vol_cap, gap_take)

    close_vals = df["close"].to_numpy()
    open_vals = df["open"].to_numpy()
    week_ret_vals = ind["week_ret"].to_numpy()
    vol_ratio_vals = ind["vol_ratio"].to_numpy()

    n = len(df)
    dow_vals = df.index.dayofweek.to_numpy()

    # Última barra de cada día calendario (estructura de sesión, no precio
    # futuro desconocido): la hora de cierre de cada día es un hecho del
    # calendario de negociación, no una predicción.
    cal_date = df.index.normalize()
    ts_series = pd.Series(df.index, index=df.index)
    day_last_ts = ts_series.groupby(cal_date).transform("max")
    is_last_bar_of_day = (df.index == day_last_ts).to_numpy()

    is_friday_last_bar = is_last_bar_of_day & (dow_vals == 4)

    week_ret_ok = np.where(np.isnan(week_ret_vals), False, week_ret_vals <= week_ret_thresh)
    vol_ok = np.where(np.isnan(vol_ratio_vals), False, vol_ratio_vals <= vol_cap)

    entries_bool = is_friday_last_bar & week_ret_ok & vol_ok

    # Conteo de barras desde la última entrada y precio de referencia de la
    # entrada, calculados hacia adelante sin usar información futura.
    bars_since = np.full(n, -1, dtype=int)
    entry_close = np.full(n, np.nan)
    last_entry_i = -1
    last_price = np.nan
    for i in range(n):
        if entries_bool[i]:
            last_entry_i = i
            last_price = close_vals[i]
        bars_since[i] = (i - last_entry_i) if last_entry_i >= 0 else -1
        entry_close[i] = last_price

    with np.errstate(invalid="ignore", divide="ignore"):
        gap_vs_entry = (open_vals - entry_close) / entry_close
    gap_vs_entry = np.where(np.isfinite(gap_vs_entry), gap_vs_entry, -np.inf)

    hold_exit = bars_since == hold_bars
    gap_exit = (bars_since == 1) & (gap_vs_entry >= gap_take)

    exits_bool = hold_exit | gap_exit

    entries = pd.Series(entries_bool, index=df.index).fillna(False)
    exits = pd.Series(exits_bool, index=df.index).fillna(False)

    return entries, exits