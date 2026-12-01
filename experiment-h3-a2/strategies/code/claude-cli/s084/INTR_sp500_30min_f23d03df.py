import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hold_bars": (2, 12, "int"),
    "atr_period": (10, 30, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "min_drop": (0.0, 0.5, "float"),
}


def _session_bar_index(df):
    day = df.index.normalize()
    same_day = day == day.to_series().shift(1).values
    bar_idx = np.zeros(len(df), dtype=int)
    counter = 0
    prev_day = None
    days = day.to_numpy()
    for i in range(len(df)):
        if prev_day is None or days[i] != prev_day:
            counter = 0
        else:
            counter += 1
        bar_idx[i] = counter
        prev_day = days[i]
    return pd.Series(bar_idx, index=df.index)


def indicators(df, hold_bars, atr_period, stop_atr, min_drop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    day = df.index.normalize()
    weekday = pd.Series(day, index=df.index).dt.dayofweek  # 0=Mon ... 4=Fri

    bar_in_session = _session_bar_index(df)
    is_first_bar = (bar_in_session == 0)

    # sesión (día) del retorno close-to-close diario, calculado con el cierre
    # del último bar de cada día. Usamos el close de la barra actual agrupado
    # por día para construir el cierre diario, pero solo referenciamos el
    # cierre del día ANTERIOR ya completado (shift(1) sobre valores diarios).
    daily_close = close.groupby(day).transform("last")
    # el cierre diario "conocido" en cada barra es el de la sesión anterior
    # completa: tomamos la serie de cierres diarios únicos y la desplazamos.
    unique_days = pd.Series(day.unique()).sort_values()
    daily_close_series = pd.Series(
        close.groupby(day).last().reindex(unique_days).values,
        index=unique_days,
    )
    prev_daily_close = daily_close_series.shift(1)
    prev_prev_daily_close = daily_close_series.shift(2)
    prev_session_return = (prev_daily_close - prev_prev_daily_close) / prev_prev_daily_close
    prev_session_return_map = prev_session_return.reindex(day.values)
    prev_session_return_map.index = df.index

    # ATR de atr_period barras, solo con datos pasados/actuales
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    ind = pd.DataFrame(index=df.index)
    ind["weekday"] = weekday
    ind["bar_in_session"] = bar_in_session
    ind["is_first_bar"] = is_first_bar
    ind["prev_session_return"] = prev_session_return_map
    ind["atr"] = atr
    ind["is_wed_or_thu"] = weekday.isin([2, 3])
    ind["condition_met"] = (
        ind["is_wed_or_thu"]
        & ind["is_first_bar"]
        & (ind["prev_session_return"] < -min_drop / 100.0)
    )
    return ind


def generate_signals(df, hold_bars, atr_period, stop_atr, min_drop):
    ind = indicators(df, hold_bars, atr_period, stop_atr, min_drop)
    close = df["close"]

    entries = ind["condition_met"].fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    bar_in_session = ind["bar_in_session"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()
    entries_vals = entries.to_numpy()

    i = 0
    while i < n:
        if entries_vals[i]:
            entry_price = close_vals[i]
            entry_session_bar = bar_in_session[i]
            atr_at_entry = atr_vals[i]
            j = i + 1
            bars_held = 0
            while j < n:
                bars_held += 1
                # fin de sesión: la barra j pertenece a un día distinto
                # (bar_in_session vuelve a 0) -> salimos en la última barra
                # de la sesión de entrada, es decir en j-1 si j ya es nuevo día.
                new_session = bar_in_session[j] == 0
                if new_session:
                    exits.iloc[j - 1] = True
                    break

                ret = (close_vals[j] - entry_price) / entry_price
                stop_hit = False
                if not math.isnan(atr_at_entry) and entry_price != 0:
                    stop_level = -stop_atr * (atr_at_entry / entry_price)
                    if ret < stop_level:
                        stop_hit = True

                if stop_hit or bars_held >= hold_bars:
                    exits.iloc[j] = True
                    break
                j += 1
            else:
                # se acabó el df sin cerrar sesión ni tocar límites
                exits.iloc[n - 1] = True
            i = j + 1
        else:
            i += 1

    return entries, exits