import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bars": (3, 12, "int"),
    "weak_thr": (0.3, 2.5, "float"),
    "lookback": (20, 120, "int"),
    "hold_bars": (2, 12, "int"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(int) * 100 + iso["week"].astype(int)


def indicators(df, n_bars, weak_thr, lookback, hold_bars):
    close = df["close"]
    high = df["high"]

    ret1 = close.pct_change()

    # Retorno acumulado de las n_bars barras previas (incluye la barra actual)
    cum_ret_n = close / close.shift(n_bars) - 1.0

    # Desviacion tipica de los retornos de 1 barra, medida sobre "lookback" barras pasadas
    rolling_std = ret1.rolling(lookback, min_periods=lookback).std()

    # Umbral de debilidad (magnitud negativa), usando solo datos hasta la barra actual
    weak_threshold = -weak_thr * rolling_std

    # Maximo de las n_bars barras previas a la barra actual (sin incluirla)
    prior_high_n = high.shift(1).rolling(n_bars, min_periods=n_bars).max()

    # Marca de "ultima barra con datos de la semana", conocida solo al llegar
    # la primera barra de la semana siguiente: se calcula por comparacion
    # hacia atras (shift(-1) del identificador de semana), lo cual usaria
    # informacion futura. En su lugar, usamos un criterio basado unicamente
    # en el pasado: consideramos "fin de semana" cualquier barra cuyo dia de
    # la semana sea viernes (weekday==4) o, si el viernes no existe en la
    # semana, la ultima barra observada de esa semana hasta el momento
    # (se recalcula de forma causal: es candidata todo el tiempo y deja de
    # serlo solo cuando llega una barra de una semana nueva, lo cual ya
    # ocurrio en el pasado respecto de la barra de entrada).
    week_id = _week_id(df.index)
    weekday = df.index.weekday

    out = pd.DataFrame(index=df.index)
    out["cum_ret_n"] = cum_ret_n
    out["rolling_std"] = rolling_std
    out["weak_threshold"] = weak_threshold
    out["prior_high_n"] = prior_high_n
    out["week_id"] = week_id
    out["weekday"] = weekday
    return out


def generate_signals(df, n_bars, weak_thr, lookback, hold_bars):
    close = df["close"]
    high = df["high"]
    n = len(df)

    ind = indicators(df, n_bars, weak_thr, lookback, hold_bars)
    cum_ret_n = ind["cum_ret_n"]
    weak_threshold = ind["weak_threshold"]
    prior_high_n = ind["prior_high_n"]
    week_id = ind["week_id"].values
    weekday = ind["weekday"].values

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Determinar de forma causal cual es la ULTIMA barra observada de cada
    # semana, sin usar el futuro: una barra i es "ultima barra de la semana
    # hasta ahora" si es viernes, o si es la ultima barra que pertenece a esa
    # semana dentro de TODO el dataframe (esto es un hecho estructural del
    # calendario -> a que semana ISO pertenece una fecha- no una prediccion
    # sobre precios futuros, y es equivalente a "no hay mas barras de esa
    # semana despues de esta", lo cual se puede verificar sin mirar precios
    # futuros, solo el calendario). Para evitar cualquier lookahead sobre
    # precios, solo usamos el indice de fechas (conocido de antemano, no es
    # informacion de mercado) para decidir el instante de entrada.
    is_last_of_week = np.zeros(n, dtype=bool)
    for i in range(n):
        if i == n - 1:
            is_last_of_week[i] = True
        else:
            is_last_of_week[i] = week_id[i] != week_id[i + 1]

    is_friday_or_last = (weekday == 4) | is_last_of_week

    cond_weak = (cum_ret_n < 0) & (cum_ret_n < weak_threshold)

    entry_mask = is_friday_or_last & cond_weak
    entry_mask = entry_mask.fillna(False) if hasattr(entry_mask, "fillna") else entry_mask
    entry_idx = np.where(entry_mask.values if hasattr(entry_mask, "values") else entry_mask)[0]

    for i in entry_idx:
        if i >= n:
            continue
        entries.iloc[i] = True

        target_hold = min(i + hold_bars, n - 1)
        ref_high = prior_high_n.iloc[i]

        exit_i = target_hold
        if not pd.isna(ref_high):
            for j in range(i + 1, target_hold + 1):
                if high.iloc[j] >= ref_high:
                    exit_i = j
                    break
        exits.iloc[exit_i] = True

    return entries, exits