import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (5, 60, "int"),        # sesiones cerradas usadas para estimar la volatilidad diaria reciente
    "k_caida": (0.3, 3.0, "float"), # caida minima del dia, en desviaciones de volatilidad propia, para entrar
    "hold_bars": (1, 7, "int"),     # numero de barra (1-indexada) de la sesion siguiente en la que se sale
}


def _session_dates(df):
    # Fecha (sin hora) de cada barra: sirve para agrupar por sesion sin usar informacion futura.
    return df.index.normalize()


def indicators(df, n_vol, k_caida, hold_bars):
    dates = _session_dates(df)

    # Apertura de la sesion en curso: solo usa la primera barra de ESE mismo dia (ya ocurrida).
    day_open = df.groupby(dates)["open"].transform("first")

    # Retorno intradia hasta la barra actual, causal (usa close actual y open de apertura del propio dia).
    r_dia = df["close"] / day_open - 1.0

    # Retorno diario cierre-a-cierre, uno por sesion (indexado por fecha de esa sesion).
    daily_close = df.groupby(dates)["close"].last()
    daily_close.index = pd.to_datetime(daily_close.index)
    ret_day = daily_close.pct_change()

    # Volatilidad reciente calculada SOLO con sesiones ya cerradas ANTES del dia en curso:
    # shift(1) excluye el retorno del propio dia (que aun no se conoce durante ese dia),
    # y el rolling se aplica sobre retornos estrictamente pasados.
    vol_prior = ret_day.shift(1).rolling(n_vol, min_periods=n_vol).std()

    # Se mapea el valor de volatilidad (conocido al INICIO de cada sesion) a todas las barras de esa sesion.
    vol_reciente = vol_prior.reindex(dates)
    vol_reciente.index = df.index

    r_norm = r_dia / vol_reciente

    out = pd.DataFrame(
        {
            "day_open": day_open,
            "r_dia": r_dia,
            "vol_reciente": vol_reciente,
            "r_norm": r_norm,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_vol, k_caida, hold_bars):
    dates = _session_dates(df)
    ind = indicators(df, n_vol, k_caida, hold_bars)
    r_norm = ind["r_norm"]

    bar_num = df.groupby(dates).cumcount()  # 0-indexado dentro de cada sesion
    session_size = df.groupby(dates)["close"].transform("size")

    # Penultima barra ya cerrada de la sesion (indice size-2, 0-indexado).
    is_penultimate = bar_num == (session_size - 2)

    entries_raw = is_penultimate & (r_norm < -k_caida) & r_norm.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    entries.loc[entries_raw] = True

    # Mapa fecha -> siguiente fecha de sesion presente en el dataframe (orden cronologico real de los datos).
    unique_dates = pd.DatetimeIndex(sorted(pd.unique(dates)))
    next_date_of = pd.Series(unique_dates[1:].append(pd.DatetimeIndex([pd.NaT])), index=unique_dates)

    # Para cada fecha, el timestamp de su barra numero `hold_bars` (1-indexada) -> bar_num == hold_bars-1.
    target_bar_num = hold_bars - 1
    is_target_bar = bar_num == target_bar_num
    target_ts_by_date = pd.Series(df.index[is_target_bar], index=dates[is_target_bar])
    target_ts_by_date = target_ts_by_date[~target_ts_by_date.index.duplicated(keep="first")]

    entry_dates = dates[entries_raw.values]
    next_dates = next_date_of.reindex(entry_dates).values
    next_dates = pd.DatetimeIndex(next_dates)

    valid = ~pd.isna(next_dates)
    exit_ts = target_ts_by_date.reindex(next_dates[valid])
    exit_ts = exit_ts.dropna()

    exits.loc[exit_ts.values] = True

    return entries, exits