import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dip_pct": (0.01, 0.06, "float"),
    "vol_ratio": (0.5, 2.0, "float"),
    "vol_window": (12, 72, "int"),
    "exit_hour": (0, 20, "int"),
}


def _friday_close_series(df):
    # Para cada barra, el cierre de la última barra del viernes previo a esa barra.
    dow = df.index.dayofweek  # Monday=0 ... Sunday=6
    is_friday = dow == 4
    friday_close = df["close"].where(is_friday)
    friday_close_ffill = friday_close.ffill()
    # Evitar usar el viernes "actual" si la barra en curso es viernes: solo nos importa
    # para sábado/domingo, donde ffill ya trae el último viernes completo (no hay fuga futura).
    return friday_close_ffill


def indicators(df, dip_pct, vol_ratio, vol_window, exit_hour):
    close = df["close"]
    volume = df["volume"]
    dow = df.index.dayofweek
    hour = df.index.hour

    friday_close = _friday_close_series(df)
    dip_from_friday = (close - friday_close) / friday_close

    vol_mean = volume.rolling(window=vol_window, min_periods=vol_window).mean()
    vol_ratio_val = volume / vol_mean

    prev_close = close.shift(1)
    close_rising = close - prev_close

    is_weekend = (dow == 5) | (dow == 6)
    is_monday_exit_hour = (dow == 0) & (hour >= exit_hour)

    out = pd.DataFrame(index=df.index)
    out["friday_close"] = friday_close
    out["dip_from_friday"] = dip_from_friday
    out["vol_mean"] = vol_mean
    out["vol_ratio_val"] = vol_ratio_val
    out["close_rising"] = close_rising
    out["is_weekend"] = is_weekend.astype(float)
    out["is_monday_exit_hour"] = is_monday_exit_hour.astype(float)
    return out


def generate_signals(df, dip_pct, vol_ratio, vol_window, exit_hour):
    close = df["close"]
    volume = df["volume"]
    dow = df.index.dayofweek
    hour = df.index.hour

    friday_close = _friday_close_series(df)
    dip_from_friday = (close - friday_close) / friday_close

    vol_mean = volume.rolling(window=vol_window, min_periods=vol_window).mean()
    vol_ratio_val = volume / vol_mean

    prev_close = close.shift(1)

    is_weekend = (dow == 5) | (dow == 6)

    dip_condition = dip_from_friday <= -dip_pct
    stabilizing = close > prev_close
    vol_condition = vol_ratio_val.fillna(np.inf) <= vol_ratio

    entries = is_weekend & dip_condition & stabilizing & vol_condition
    entries = entries.fillna(False)

    is_monday = dow == 0
    monday_exit_hour_reached = is_monday & (hour >= exit_hour)
    recovered = close >= friday_close

    exits = monday_exit_hour_reached | recovered
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits