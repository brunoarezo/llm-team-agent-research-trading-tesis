import pandas as pd
import numpy as np

PARAM_SPACE = {
    "close_hour": (14, 23, "int"),       # hora (0-23) de la barra que se considera "cierre de viernes"
    "min_drop_pct": (0.0, 1.0, "float"), # caida minima acumulada del viernes (en %) para disparar entrada
    "hold_bars": (6, 72, "int"),         # barras tras la reapertura del domingo/lunes antes de salir forzado
    "take_pct": (0.5, 5.0, "float"),     # toma de beneficio (%) desde el precio de entrada
}


def _build_base(df, close_hour):
    weekday = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    date = pd.Series(df.index.date, index=df.index)

    # Retorno acumulado del viernes: open de la primera barra del dia (viernes) vs close actual.
    # transform('first') usa el primer valor cronologico del grupo (dato ya disponible cuando
    # llegan las barras posteriores del mismo dia), no usa informacion futura.
    friday_mask = weekday == 4
    day_open = df['open'].groupby(date).transform('first')
    friday_cum_ret = pd.Series(np.nan, index=df.index)
    friday_cum_ret[friday_mask] = (df['close'][friday_mask] / day_open[friday_mask]) - 1.0

    # Barra de "cierre de viernes": la hora declarada del viernes (no se usa shift(-1) ni se mira
    # la barra siguiente; se fija por calendario/hora ya conocida en la propia barra).
    is_friday_close_bar = friday_mask & (hour == close_hour)

    # Primera barra del lunes: comparacion solo contra la barra anterior (shift(1), dato pasado).
    is_monday_first_bar = (weekday == 0) & (weekday.shift(1) != 0)
    is_monday_first_bar = is_monday_first_bar.fillna(False)

    # Barras transcurridas desde la reapertura del lunes (incluyendo esa barra = 0).
    monday_group = is_monday_first_bar.cumsum()
    bars_since_monday = df.groupby(monday_group).cumcount().astype(float)
    bars_since_monday = pd.Series(bars_since_monday.values, index=df.index)

    return friday_cum_ret, is_friday_close_bar, bars_since_monday


def indicators(df, close_hour, min_drop_pct, hold_bars, take_pct):
    friday_cum_ret, is_friday_close_bar, bars_since_monday = _build_base(df, close_hour)

    raw_entry = is_friday_close_bar & (friday_cum_ret <= -(min_drop_pct / 100.0))
    raw_entry = raw_entry.fillna(False)

    # Precio de entrada propagado solo hacia adelante (ffill usa unicamente datos pasados/actuales).
    entry_price = df['close'].where(raw_entry).ffill()
    return_since_entry = (df['close'] / entry_price) - 1.0

    out = pd.DataFrame(index=df.index)
    out['friday_cum_ret'] = friday_cum_ret
    out['is_friday_close_bar'] = is_friday_close_bar.astype(float)
    out['bars_since_monday'] = bars_since_monday
    out['entry_price'] = entry_price
    out['return_since_entry'] = return_since_entry
    return out


def generate_signals(df, close_hour, min_drop_pct, hold_bars, take_pct):
    friday_cum_ret, is_friday_close_bar, bars_since_monday = _build_base(df, close_hour)

    entries = (is_friday_close_bar & (friday_cum_ret <= -(min_drop_pct / 100.0))).fillna(False)

    entry_price = df['close'].where(entries).ffill()
    return_since_entry = (df['close'] / entry_price) - 1.0

    exit_by_time = bars_since_monday == float(hold_bars)
    exit_by_profit = return_since_entry >= (take_pct / 100.0)

    exits = (exit_by_time | exit_by_profit).fillna(False)
    exits = exits & entry_price.notna()

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits