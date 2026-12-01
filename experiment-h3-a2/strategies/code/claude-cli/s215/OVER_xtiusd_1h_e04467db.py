import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 23, "int"),
    "act_n": (4, 20, "int"),
    "estructura_n": (10, 120, "int"),
    "hold_bars": (1, 10, "int"),
}


def _friday_close_mask(df, hora_cierre):
    dow = df.index.dayofweek
    hour = df.index.hour
    return (dow == 4) & (hour == hora_cierre)


def _reopen_mask(df):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    dow_prev = dow.shift(1)
    return dow_prev.isin([4, 5]) & dow.isin([0, 6]) & (dow != dow_prev)


def indicators(df, hora_cierre, act_n, estructura_n, hold_bars):
    fecha = df.index.date

    # Retorno de la sesion del viernes hasta la barra actual (apertura del
    # dia -> close actual). transform('first') solo usa la primera barra del
    # dia, que siempre es anterior o igual a la barra actual.
    apertura_dia = df.groupby(fecha)["open"].transform("first")
    retorno_sesion_viernes = df["close"] / apertura_dia - 1.0

    # Volumen acumulado de la sesion (tics) hasta la barra actual dentro del
    # mismo dia.
    vol_acumulado_sesion = df.groupby(fecha)["volume"].cumsum()

    fridays_mask = _friday_close_mask(df, hora_cierre)
    vol_cierre_viernes = vol_acumulado_sesion.where(fridays_mask)

    # Mediana historica del volumen de cierre de viernes, usando solo
    # semanas ESTRICTAMENTE anteriores (shift(1) hacia atras dentro de la
    # subserie semanal de viernes).
    serie_viernes = vol_cierre_viernes.dropna()
    min_p = max(2, act_n // 2)
    mediana_historica_viernes = (
        serie_viernes.shift(1).rolling(act_n, min_periods=min_p).median()
    )
    vol_mediana_historica = mediana_historica_viernes.reindex(df.index)

    # Minimo movil de cierre (incluye la barra actual) para detectar si el
    # precio esta haciendo un nuevo minimo estructural.
    min_p_estruct = max(2, estructura_n // 2)
    roll_min_estructura = df["close"].rolling(
        estructura_n, min_periods=min_p_estruct
    ).min()

    reopen = _reopen_mask(df)

    out = pd.DataFrame(index=df.index)
    out["retorno_sesion_viernes"] = retorno_sesion_viernes
    out["vol_acumulado_sesion"] = vol_acumulado_sesion
    out["vol_cierre_viernes"] = vol_cierre_viernes
    out["vol_mediana_historica"] = vol_mediana_historica
    out["roll_min_estructura"] = roll_min_estructura
    out["es_barra_cierre_viernes"] = fridays_mask.astype(int)
    out["es_barra_reapertura"] = reopen.astype(int)
    return out


def generate_signals(df, hora_cierre, act_n, estructura_n, hold_bars):
    ind = indicators(df, hora_cierre, act_n, estructura_n, hold_bars)

    fridays_mask = ind["es_barra_cierre_viernes"].astype(bool)

    retorno_negativo = ind["retorno_sesion_viernes"] < 0.0

    actividad_alta = ind["vol_cierre_viernes"] > ind["vol_mediana_historica"]

    # El cierre NO es el minimo de las ultimas estructura_n barras (no se
    # compra una ruptura bajista en curso).
    no_ruptura = df["close"] > ind["roll_min_estructura"]

    entries = fridays_mask & retorno_negativo & actividad_alta & no_ruptura
    entries = entries.fillna(False)

    reopen_mask = ind["es_barra_reapertura"].astype(bool)
    # Salida incondicional: hold_bars barras despues de cada reapertura de
    # semana (solo shift hacia adelante en el tiempo, es decir, se usa
    # informacion de hold_bars barras atras -> valido, no anticipa el futuro).
    exits = reopen_mask.shift(hold_bars, fill_value=False)
    exits = exits.astype(bool)

    return entries, exits