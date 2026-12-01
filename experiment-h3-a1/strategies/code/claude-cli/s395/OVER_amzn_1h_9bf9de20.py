import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_debilidad": (1, 6, "int"),
    "umbral_debilidad": (0.0, 1.5, "float"),
    "ventana_vol": (20, 200, "int"),
    "barras_salida": (1, 5, "int"),
}


def _is_friday_last_bar(idx):
    # Marca True en la última barra disponible de cada viernes (o último
    # día hábil de la semana si no hubiera barras el viernes).
    dow = idx.to_series(index=idx).dt.dayofweek
    iso_year = idx.to_series(index=idx).dt.isocalendar().year
    iso_week = idx.to_series(index=idx).dt.isocalendar().week
    week_key = iso_year.astype(str) + "-" + iso_week.astype(str)
    # Para cada semana, el día de la semana máximo presente (último día hábil)
    max_dow_per_week = dow.groupby(week_key).transform("max")
    last_day_mask = dow == max_dow_per_week
    # Dentro de ese último día, la última barra disponible
    last_bar_mask = last_day_mask & (
        idx.to_series(index=idx).groupby(week_key).apply(
            lambda s: pd.Series(s.index == s.index.max(), index=s.index)
        ).reindex(idx).values
    )
    return last_bar_mask


def _week_key(idx):
    iso_year = idx.to_series(index=idx).dt.isocalendar().year
    iso_week = idx.to_series(index=idx).dt.isocalendar().week
    return iso_year.astype(str) + "-" + iso_week.astype(str)


def indicators(df, n_barras_debilidad, umbral_debilidad, ventana_vol, barras_salida):
    close = df["close"]
    ret = close.pct_change()

    # Volatilidad del retorno por barra usando solo datos pasados (cerrados)
    vol = ret.rolling(ventana_vol, min_periods=ventana_vol).std()

    # Retorno acumulado de las últimas n_barras_debilidad barras ya cerradas
    cum_ret_n = close.pct_change(n_barras_debilidad)

    # Normalizado por la volatilidad por barra (escalado por sqrt(n) para
    # comparar un retorno acumulado de n barras con la vol de 1 barra)
    debilidad_z = cum_ret_n / (vol * np.sqrt(n_barras_debilidad))

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_barra"] = vol
    out["cum_ret_n"] = cum_ret_n
    out["debilidad_z"] = debilidad_z
    out["umbral_debilidad"] = umbral_debilidad
    return out


def generate_signals(df, n_barras_debilidad, umbral_debilidad, ventana_vol, barras_salida):
    idx = df.index
    ind = indicators(df, n_barras_debilidad, umbral_debilidad, ventana_vol, barras_salida)
    debilidad_z = ind["debilidad_z"]

    dow = idx.to_series(index=idx).dt.dayofweek
    wk = _week_key(idx)

    # Último día hábil disponible de cada semana
    max_dow_per_week = dow.groupby(wk).transform("max")
    last_day_mask = (dow == max_dow_per_week).values

    # Última barra disponible dentro de ese último día hábil de la semana
    day_key = wk.astype(str) + "-" + dow.astype(str)
    is_last_bar_of_day = (
        pd.Series(idx, index=idx).groupby(day_key).transform("max") == pd.Series(idx, index=idx)
    ).values

    friday_last_bar = last_day_mask & is_last_bar_of_day

    # Condición de debilidad: retorno acumulado negativo y por debajo del
    # umbral en desviaciones típicas (usa solo barras ya cerradas, es decir
    # debilidad_z en la propia última barra del viernes, calculada con datos
    # hasta esa barra inclusive - no hay look-ahead porque la entrada ocurre
    # en esa misma barra al cierre)
    condicion_debilidad = (debilidad_z < 0) & (debilidad_z < -umbral_debilidad)

    entries = pd.Series(friday_last_bar & condicion_debilidad.values, index=idx)

    # Primer día hábil de cada semana (lunes u otro)
    min_dow_per_week = dow.groupby(wk).transform("min")
    first_day_mask = (dow == min_dow_per_week).values

    # Numerar las barras dentro del primer día hábil de la semana, contando
    # desde la apertura (posición 0, 1, 2, ...)
    first_day_key = wk.astype(str) + "-" + dow.astype(str)
    first_day_key_masked = pd.Series(np.where(first_day_mask, first_day_key, "NA"), index=idx)
    bar_num_in_day = first_day_key_masked.groupby(first_day_key_masked).cumcount() if False else None

    # Cálculo manual del número de barra dentro del grupo (día) usando groupby cumcount
    grp = pd.Series(first_day_key, index=idx)
    bar_position = grp.groupby(grp).cumcount()

    exits_mask = first_day_mask & (bar_position.values == (barras_salida - 1))
    exits = pd.Series(exits_mask, index=idx)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits