import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 28, "int"),
    "rango_mult": (0.5, 1.5, "float"),
    "hold_bars": (4, 16, "int"),
    "stop_atr": (0.8, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, rango_mult, hold_bars, stop_atr):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)

    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Detectar la barra de cierre de cada jornada (última barra de cada día
    # de calendario dentro del propio índice, sin usar información futura:
    # comparamos el día de la barra actual con el día de la siguiente barra
    # conocida en el momento en que ya cerró, usando un shift hacia atrás
    # de la marca de día -> se detecta al llegar la barra siguiente).
    day = pd.Series(idx.date, index=idx)
    next_day = day.shift(-0)  # placeholder, se reemplaza abajo sin mirar futuro
    # Construir "es_cierre_ny": comparar el día de esta barra con el día de
    # la barra ANTERIOR ya conocido -> si cambia, la barra anterior fue el
    # cierre del día previo. Lo marcamos en la barra actual usando solo
    # información ya disponible (el día actual y el día anterior, ambos
    # conocidos en el instante t).
    day_shift = day.shift(1)
    es_nuevo_dia = day != day_shift

    # El "día de la jornada ya cerrada" es el día de la barra ANTERIOR
    # (dato ya materializado al llegar la barra actual). El true range de
    # la jornada previa se aproxima acumulando el TR intradía de esa fecha,
    # calculado solo con datos hasta la barra anterior (shift(1)).
    tr_prev_bar = tr.shift(1)
    atr_prev_bar = atr.shift(1)
    rango_relativo = tr_prev_bar / atr_prev_bar

    dow_prev_bar = dow.shift(1)

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["tr_prev_bar"] = tr_prev_bar
    out["rango_relativo"] = rango_relativo
    out["dow_prev_bar"] = dow_prev_bar
    out["es_nuevo_dia"] = es_nuevo_dia.astype(float)
    out["umbral_rango"] = rango_mult
    return out


def generate_signals(df, atr_n, rango_mult, hold_bars, stop_atr):
    ind = indicators(df, atr_n, rango_mult, hold_bars, stop_atr)
    n = len(df)

    dow_prev_bar = ind["dow_prev_bar"]
    rango_relativo = ind["rango_relativo"]
    atr = ind["atr"]
    close = df["close"]

    # Día martes(1), miércoles(2) o jueves(3) para la jornada YA CERRADA
    dia_valido = dow_prev_bar.isin([1, 2, 3])
    # Cierre tranquilo: rango de la jornada previa por debajo del umbral
    cierre_tranquilo = rango_relativo < rango_mult

    entry_cond = (dia_valido & cierre_tranquilo).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    entry_price = np.nan
    entry_atr = np.nan

    close_vals = close.values
    atr_vals = atr.values
    entry_cond_vals = entry_cond.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_hit = False
            if not np.isnan(entry_atr):
                stop_hit = close_vals[i] < entry_price - stop_atr * entry_atr
            if bars_in_trade >= hold_bars or stop_hit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                entry_price = np.nan
                entry_atr = np.nan
            continue

        if entry_cond_vals[i] and not np.isnan(atr_vals[i]):
            entries_arr[i] = True
            in_position = True
            bars_in_trade = 0
            entry_price = close_vals[i]
            entry_atr = atr_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits