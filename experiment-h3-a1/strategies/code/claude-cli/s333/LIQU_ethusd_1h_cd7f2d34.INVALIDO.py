import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (14, 23, "int"),
    "exit_hour": (6, 16, "int"),
    "w_th": (0.005, 0.05, "float"),
    "fri_close_hour": (18, 23, "int"),
}


def _weekend_return(df, fri_close_hour):
    idx = df.index
    dow = idx.dayofweek  # Monday=0 ... Sunday=6
    hour = idx.hour

    # Ubicar, para cada barra, el precio de cierre del viernes a fri_close_hour
    is_fri_close_bar = (dow == 4) & (hour == fri_close_hour)
    fri_close_price = pd.Series(np.where(is_fri_close_bar, df["close"], np.nan), index=idx)
    # Propagar hacia adelante SOLO con info pasada (ffill no usa el futuro)
    fri_close_price = fri_close_price.ffill()

    weekend_ret = (df["close"] - fri_close_price) / fri_close_price
    return weekend_ret, fri_close_price


def indicators(df, entry_hour, exit_hour, w_th, fri_close_hour):
    weekend_ret, fri_close_price = _weekend_return(df, fri_close_hour)

    out = pd.DataFrame(index=df.index)
    out["fri_close_price"] = fri_close_price
    out["weekend_return"] = weekend_ret
    out["dayofweek"] = df.index.dayofweek
    out["hour"] = df.index.hour
    return out


def generate_signals(df, entry_hour, exit_hour, w_th, fri_close_hour):
    ind = indicators(df, entry_hour, exit_hour, w_th, fri_close_hour)

    dow = ind["dayofweek"]
    hour = ind["hour"]

    is_sunday_entry_bar = (dow == 6) & (hour == entry_hour)
    weak_weekend = ind["weekend_return"] < -w_th

    entries = is_sunday_entry_bar & weak_weekend
    entries = entries.fillna(False)

    is_monday_exit_bar = (dow == 0) & (hour == exit_hour)
    recovered = df["close"] >= ind["fri_close_price"]
    recovered = recovered.fillna(False)

    exits = (is_monday_exit_bar | recovered) & ~entries
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits