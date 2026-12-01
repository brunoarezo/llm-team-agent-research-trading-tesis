import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 60, "int"),        # dias previos para estimar sigma del retorno de ultima barra
    "weak_mult": (0.5, 3.0, "float"),  # umbral de debilidad en unidades de sigma
    "floor_frac": (0.05, 0.5, "float"),  # margen minimo sobre el minimo del dia
    "range_mult": (1.0, 4.0, "float"),   # rango maximo permitido en unidades de ATR diario
    "atr_n": (5, 30, "int"),        # dias previos para el ATR (rango diario)
}

# Convenciones de barra horaria (bar timestamp = inicio de la barra, RTH ~9:30-16:00):
#   primera barra de sesion -> hour == 9
#   ultima barra de sesion  -> hour == 15
_FIRST_BAR_HOUR = 9
_LAST_BAR_HOUR = 15


def _day_key(df):
    # clave de dia, no usa nada del futuro: es solo la fecha calendario de cada timestamp
    return pd.Series(df.index.normalize(), index=df.index)


def indicators(df, vol_n, weak_mult, floor_frac, range_mult, atr_n):
    day_key = _day_key(df)

    # Maximo/minimo del dia calculados de forma expandida (solo con barras ya vistas
    # dentro del mismo dia): en la ultima barra de la sesion coinciden con el
    # maximo/minimo real del dia, pero en ningun momento se usa una barra futura.
    day_high = df.groupby(day_key)["high"].cummax()
    day_low = df.groupby(day_key)["low"].cummin()
    day_range = day_high - day_low

    hour = df.index.hour
    is_last_bar = pd.Series(hour == _LAST_BAR_HOUR, index=df.index)
    is_first_bar = pd.Series(hour == _FIRST_BAR_HOUR, index=df.index)

    # Retorno de la ultima barra de sesion (dato de la propia barra, ya cerrada).
    bar_ret = df["close"] / df["open"] - 1.0
    last_bar_ret = bar_ret.where(is_last_bar)

    # Serie "diaria" formada solo por las barras de cierre de sesion, en orden
    # cronologico. sigma_daily de la fecha D usa exclusivamente los vol_n valores
    # de dias ANTERIORES a D (shift(1) excluye el propio dia).
    lb_ret_daily = last_bar_ret.dropna()
    sigma_daily = lb_ret_daily.rolling(vol_n, min_periods=vol_n).std().shift(1)

    day_range_daily = day_range.where(is_last_bar).dropna()
    atr_daily = day_range_daily.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    # Mapear los valores diarios (ya desplazados un dia) de vuelta a todas las
    # barras de ese dia. Al estar shift(1), el valor asignado a un dia D solo
    # depende de informacion de dias estrictamente anteriores a D.
    day_of_lb = day_key.loc[lb_ret_daily.index]
    sigma_map = pd.Series(sigma_daily.values, index=day_of_lb.values)
    sigma_map = sigma_map[~sigma_map.index.duplicated(keep="last")]
    sigma = day_key.map(sigma_map)

    day_of_range = day_key.loc[day_range_daily.index]
    atr_map = pd.Series(atr_daily.values, index=day_of_range.values)
    atr_map = atr_map[~atr_map.index.duplicated(keep="last")]
    atr = day_key.map(atr_map)

    out = pd.DataFrame(index=df.index)
    out["day_high"] = day_high
    out["day_low"] = day_low
    out["day_range"] = day_range
    out["last_bar_ret"] = last_bar_ret
    out["sigma"] = sigma
    out["atr"] = atr
    out["is_last_bar"] = is_last_bar
    out["is_first_bar"] = is_first_bar
    return out


def generate_signals(df, vol_n, weak_mult, floor_frac, range_mult, atr_n):
    ind = indicators(df, vol_n, weak_mult, floor_frac, range_mult, atr_n)

    weakness = ind["last_bar_ret"] < (-weak_mult * ind["sigma"])
    not_at_low = df["close"] > (ind["day_low"] + floor_frac * ind["day_range"])
    range_ok = ind["day_range"] <= (range_mult * ind["atr"])

    entries = ind["is_last_bar"] & weakness & not_at_low & range_ok
    entries = entries.fillna(False).astype(bool)

    exits = ind["is_first_bar"].fillna(False).astype(bool)

    return entries, exits