import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre_viernes": (10, 20, "int"),
    "vol_n": (5, 30, "int"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
}


def _bars_since_monday_open(df):
    """Contador causal de barras transcurridas desde la barra de reapertura
    del lunes (la propia barra de reapertura vale 0, la siguiente 1, etc.)."""
    weekday = pd.Series(df.index.weekday, index=df.index)
    date = pd.Series(df.index.normalize(), index=df.index)
    is_new_day = date != date.shift(1)
    is_new_day.iloc[0] = True
    is_monday_open = (weekday == 0) & is_new_day
    week_group = is_monday_open.cumsum()
    ordinal = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_open = ordinal.groupby(week_group).cumcount()
    return bars_since_open


def indicators(df, hora_cierre_viernes, vol_n, vol_mult, hold_bars):
    close = df["close"]

    # Retorno log y volatilidad realizada, ambos causales (solo barras cerradas).
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_n, min_periods=vol_n).std()
    vol_median_250 = realized_vol.rolling(window=250, min_periods=50).median()
    vol_threshold = vol_mult * vol_median_250

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # Candidata a "ultima barra del viernes con hora <= hora_cierre_viernes":
    # en una rejilla fija de 2h esto se determina con la propia hora de la
    # barra (sin mirar barras futuras): la hora cumple el umbral pero el
    # siguiente hueco de 2h ya no lo cumpliria.
    is_friday = weekday == 4
    friday_last_bar = is_friday & (hour <= hora_cierre_viernes) & ((hour + 2) > hora_cierre_viernes)

    bars_since_monday_open = _bars_since_monday_open(df)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["vol_median_250"] = vol_median_250
    out["vol_threshold"] = vol_threshold
    out["weekday"] = weekday
    out["hour"] = hour
    out["friday_last_bar"] = friday_last_bar.astype(float)
    out["bars_since_monday_open"] = bars_since_monday_open.astype(float)
    return out


def generate_signals(df, hora_cierre_viernes, vol_n, vol_mult, hold_bars):
    ind = indicators(df, hora_cierre_viernes, vol_n, vol_mult, hold_bars)

    calm = ind["realized_vol"] <= ind["vol_threshold"]
    calm = calm.fillna(False)

    friday_last_bar = ind["friday_last_bar"].astype(bool)

    entries = friday_last_bar & calm

    bars_since_open = ind["bars_since_monday_open"]
    scheduled_exit = bars_since_open == hold_bars
    forced_exit = bars_since_open > 12
    exits = (scheduled_exit | forced_exit).fillna(False)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits