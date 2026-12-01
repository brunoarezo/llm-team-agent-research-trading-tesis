import pandas as pd
import numpy as np

PARAM_SPACE = {
    "W": (5, 30, "int"),
    "u": (0.2, 2.5, "float"),
    "hold_bars": (1, 12, "int"),
}


def _week_id(df):
    iso = df.index.isocalendar()
    wid = iso["year"].to_numpy(dtype=np.int64) * 100 + iso["week"].to_numpy(dtype=np.int64)
    return pd.Series(wid, index=df.index, name="week_id")


def indicators(df, W, u, hold_bars):
    week_id = _week_id(df)

    tmp = pd.DataFrame(index=df.index)
    tmp["week_id"] = week_id
    tmp["open"] = df["open"]
    tmp["close"] = df["close"]

    weekly = tmp.groupby("week_id").agg(w_open=("open", "first"), w_close=("close", "last"))
    weekly["w_ret"] = weekly["w_close"] / weekly["w_open"] - 1.0

    # Solo la semana anterior, ya cerrada, es utilizable -> shift(1) a nivel semanal
    prev_ret_by_week = weekly["w_ret"].shift(1)
    std_by_week = weekly["w_ret"].shift(1).rolling(W, min_periods=W).std()

    # map() alinea por clave (week_id) devolviendo una Serie con el MISMO index que df
    prev_week_ret = week_id.map(prev_ret_by_week)
    ret_std = week_id.map(std_by_week)

    out = pd.DataFrame(index=df.index)
    out["prev_week_ret"] = prev_week_ret
    out["ret_std"] = ret_std
    out["threshold"] = u * out["ret_std"]
    return out


def generate_signals(df, W, u, hold_bars):
    ind = indicators(df, W, u, hold_bars)
    week_id = _week_id(df)

    tmp = pd.DataFrame(index=df.index)
    tmp["week_id"] = week_id
    tmp["weekday"] = df.index.dayofweek  # Monday=0 ... Sunday=6

    tmp["bar_in_week"] = tmp.groupby("week_id").cumcount()
    tmp["prev_weekday_in_week"] = tmp.groupby("week_id")["weekday"].shift(1)

    is_monday_open = (tmp["bar_in_week"] == 0) & (tmp["weekday"] == 0)

    bearish_prev_week = ind["prev_week_ret"] < 0
    magnitude_ok = ind["prev_week_ret"] < -ind["threshold"]
    valid_stats = ind["prev_week_ret"].notna() & ind["ret_std"].notna()

    entries = (is_monday_open & bearish_prev_week & magnitude_ok & valid_stats).fillna(False)
    entries = entries.reindex(df.index, fill_value=False).astype(bool)

    # marca todas las barras de una semana que tuvo entrada, para poder cerrar esa posicion
    entry_week_flag = (
        entries.astype(int).groupby(tmp["week_id"]).transform("max").astype(bool)
    )

    hit_hold_bars = tmp["bar_in_week"] == hold_bars
    # primera barra del miercoles (cierre "de facto" del martes), calculado solo con shift(1) hacia atras
    first_wednesday_bar = (tmp["weekday"] == 2) & (tmp["prev_weekday_in_week"] == 1)

    exits = (entry_week_flag & (hit_hold_bars | first_wednesday_bar)).fillna(False)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits