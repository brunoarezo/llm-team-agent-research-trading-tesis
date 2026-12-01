import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_max": (1, 4, "int"),
    "umbral_semana": (-0.03, 0.03, "float"),
    "ma_barras": (5, 60, "int"),
    "hold_barras": (1, 7, "int"),
    "usar_filtro_ma": (0, 1, "int"),
}


def _weekly_return_prior(df):
    """
    Calcula, para cada barra, el retorno de la semana natural ANTERIOR ya
    cerrada: (último close del viernes anterior) / (último close del viernes
    previo a ese) - 1. Usa solo información de barras ya cerradas antes del
    día actual (no incluye la barra actual ni el día en curso).
    """
    idx = df.index
    day = idx.normalize()
    # ISO week identifier (año, semana) para agrupar por semana natural
    iso = idx.isocalendar()
    week_key = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    week_key = pd.Series(week_key.values, index=idx)

    close = df["close"]

    # último close observado por cada semana, calculado de forma expansiva
    # (solo usando barras hasta la actual, nunca futuras)
    last_close_per_week = {}
    weekly_return = pd.Series(index=idx, dtype=float)

    week_order = []  # lista de claves de semana en orden de aparición
    week_final_close = {}  # close final conocido hasta el momento, por semana

    prev_week_key = None
    prev_week_final = None
    prev_prev_week_final = None

    for i in range(len(idx)):
        wk = week_key.iloc[i]
        c = close.iloc[i]

        if wk != prev_week_key:
            # cambiamos de semana: la semana anterior queda "cerrada"
            if prev_week_key is not None:
                prev_prev_week_final = prev_week_final
            prev_week_key = wk
            prev_week_final = None

        # retorno de la semana previa ya cerrada, usando el último close
        # conocido de la semana anterior a esa (dos semanas atrás) y el
        # último close conocido de la semana inmediatamente anterior,
        # tal como estaban ANTES de empezar la semana actual.
        if i == 0 or week_key.iloc[i] != week_key.iloc[i - 1]:
            # al entrar en una nueva semana, fijamos los valores de
            # referencia con lo que se conocía hasta el cierre anterior
            ref_last = week_final_close.get("last")
            ref_prev = week_final_close.get("prev")
            if ref_last is not None and ref_prev is not None and ref_prev != 0:
                current_week_ret = ref_last / ref_prev - 1.0
            else:
                current_week_ret = np.nan
            # este valor se usa para todas las barras de la semana actual
            week_current_ret = current_week_ret
            # al cerrar la semana que acaba de terminar, la desplazamos
            if week_final_close.get("last") is not None:
                week_final_close["prev"] = week_final_close["last"]
            week_final_close["last"] = None

        weekly_return.iloc[i] = week_current_ret
        # actualizamos el último close conocido de la semana en curso
        week_final_close["last"] = c

    return weekly_return


def _is_first_bar_of_day(df):
    idx = df.index
    day = idx.normalize()
    day_series = pd.Series(day, index=idx)
    return (day_series != day_series.shift(1)) | (np.arange(len(idx)) == 0)


def indicators(df, dia_max, umbral_semana, ma_barras, hold_barras, usar_filtro_ma):
    close = df["close"]

    weekly_ret_prior = _weekly_return_prior(df)

    weekday = pd.Series(df.index.weekday, index=df.index)
    first_bar = _is_first_bar_of_day(df).astype(float)

    ma = close.rolling(window=ma_barras, min_periods=ma_barras).mean()
    # comparamos contra el cierre del día anterior: usamos el valor del
    # close y la ma tal como estaban al cierre de la última barra del día
    # previo, propagado (shift positivo, sin mirar al futuro)
    prev_close = close.shift(1)
    prev_ma = ma.shift(1)
    below_ma = (prev_close < prev_ma).astype(float)

    out = pd.DataFrame(index=df.index)
    out["weekly_return_prior"] = weekly_ret_prior
    out["weekday"] = weekday.astype(float)
    out["first_bar_of_day"] = first_bar
    out["ma"] = ma
    out["prev_close"] = prev_close
    out["below_ma"] = below_ma
    return out


def generate_signals(df, dia_max, umbral_semana, ma_barras, hold_barras, usar_filtro_ma):
    ind = indicators(df, dia_max, umbral_semana, ma_barras, hold_barras, usar_filtro_ma)

    weekday = ind["weekday"]
    first_bar = ind["first_bar_of_day"] > 0.5
    weekly_ret_prior = ind["weekly_return_prior"]
    below_ma = ind["below_ma"] > 0.5

    cond_dia = weekday <= dia_max
    cond_semana = weekly_ret_prior < umbral_semana

    if usar_filtro_ma == 1:
        cond_ma = below_ma
    else:
        cond_ma = pd.Series(True, index=df.index)

    entries = (cond_dia & first_bar & cond_semana & cond_ma).fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.values)
    exits = pd.Series(False, index=df.index)
    for i in entry_idx:
        j = i + hold_barras
        if j < n:
            exits.iloc[j] = True
        else:
            exits.iloc[n - 1] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits