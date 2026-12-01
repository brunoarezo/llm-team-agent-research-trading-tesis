import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_dias_vol": (10, 80, "int"),
    "k_sigma": (0.5, 2.5, "float"),
    "rango_min_bps": (20, 200, "int"),
    "hold_bars": (1, 6, "int"),
    "stop_bps": (100, 500, "int"),
}

BARS_PER_DAY = 7


def _bar_index(df):
    dates = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(df.index).dt.normalize()
    date_arr = pd.Series(dates, index=df.index)
    bar_idx = date_arr.groupby(date_arr).cumcount()
    return bar_idx, date_arr


def indicators(df, n_dias_vol, k_sigma, rango_min_bps, hold_bars, stop_bps):
    bar_idx, date_arr = _bar_index(df)

    is_first_bar = bar_idx == 0

    r0 = (df["close"] / df["open"] - 1.0)
    r0_first = r0.where(is_first_bar)
    # Serie de r0 solo en la primera barra de cada día, propagada hacia adelante
    r0_first_ffill = r0_first.ffill()

    rango_first = ((df["high"] - df["low"]) / df["open"]).where(is_first_bar)
    rango_first_ffill = rango_first.ffill()

    # Para cada barra, los valores históricos de r0 de primeras barras de DIAS ANTERIORES.
    # Construimos una serie a nivel de día con r0 de la primera barra, luego calculamos
    # media/sigma sobre los n_dias_vol dias previos (shift(1) para excluir el dia actual).
    first_bar_rows = df.index[is_first_bar]
    daily_r0 = pd.Series(r0.loc[first_bar_rows].values, index=date_arr.loc[first_bar_rows].values)
    daily_r0 = daily_r0[~daily_r0.index.duplicated(keep="first")]

    sigma_daily = daily_r0.rolling(window=n_dias_vol, min_periods=n_dias_vol).std().shift(1)

    # Mapear sigma_daily (indexado por dia) a cada barra del dataframe segun su dia
    sigma_per_bar = date_arr.map(sigma_daily)

    ind = pd.DataFrame(index=df.index)
    ind["bar_idx"] = bar_idx
    ind["r0"] = r0_first_ffill
    ind["rango0"] = rango_first_ffill
    ind["sigma"] = sigma_per_bar
    ind["umbral_entrada"] = -k_sigma * ind["sigma"]
    ind["rango_min"] = rango_min_bps / 10000.0

    return ind


def generate_signals(df, n_dias_vol, k_sigma, rango_min_bps, hold_bars, stop_bps):
    ind = indicators(df, n_dias_vol, k_sigma, rango_min_bps, hold_bars, stop_bps)
    bar_idx, date_arr = _bar_index(df)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Dia en que termina la sesion (ultima barra del dia) para cada posicion de indice
    day_vals = date_arr.values
    # Precalcular ultimo indice de barra por dia usando numpy
    unique_days, inverse = np.unique(day_vals, return_inverse=True)
    day_last_idx = np.zeros(len(unique_days), dtype=int)
    for i in range(n):
        d = inverse[i]
        if i > day_last_idx[d]:
            day_last_idx[d] = i

    cond_entry_signal = (ind["bar_idx"].values == 0) & \
                         (ind["r0"].values < ind["umbral_entrada"].values) & \
                         (ind["rango0"].values > ind["rango_min"].values) & \
                         ~np.isnan(ind["sigma"].values)

    stop_frac = stop_bps / 10000.0

    i = 0
    while i < n - 1:
        if cond_entry_signal[i]:
            entry_i = i + 1  # abrir en la apertura de la segunda barra
            if entry_i >= n:
                i += 1
                continue
            d_entry = inverse[entry_i]
            last_bar_of_day = day_last_idx[d_entry]
            planned_exit = min(entry_i + hold_bars, last_bar_of_day)

            entry_price = df["open"].iloc[entry_i]
            entries.iloc[entry_i] = True

            exit_i = planned_exit
            # buscar stop anticipado revisando cierres desde entry_i hasta planned_exit
            for j in range(entry_i, planned_exit + 1):
                close_j = df["close"].iloc[j]
                if close_j / entry_price - 1.0 < -stop_frac:
                    exit_i = j
                    break

            exits.iloc[exit_i] = True
            i = exit_i + 1
        else:
            i += 1

    return entries, exits