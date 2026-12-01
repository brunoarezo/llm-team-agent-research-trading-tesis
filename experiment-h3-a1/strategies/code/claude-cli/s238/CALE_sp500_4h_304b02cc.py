import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_salida": (4.0, 5.0, "float"),
    "usar_filtro": (0.0, 1.0, "float"),
    "filtro_n": (2, 12, "int"),
    "filtro_k": (0.5, 3.0, "float"),
    "vol_lookback": (50, 200, "int"),
}


def _last_bar_of_weekday_mask(idx, weekday):
    dow = idx.dayofweek
    is_target = dow == weekday
    next_dow = np.roll(dow, -1)
    next_is_target = next_dow == weekday
    last_of_day = is_target & (~next_is_target)
    last_of_day[-1] = is_target[-1]
    return last_of_day


def indicators(df, dia_salida, usar_filtro, filtro_n, filtro_k, vol_lookback):
    close = df["close"]

    ret_n = close.pct_change(filtro_n)

    vol = close.pct_change().rolling(vol_lookback, min_periods=vol_lookback).std()

    dow = df.index.dayofweek.to_numpy()
    is_wed = pd.Series(dow == 2, index=df.index)

    salida_entera = int(round(dia_salida))
    salida_entera = min(max(salida_entera, 4), 5)
    exit_weekday = 3 if salida_entera == 4 else 4
    is_exit_day = pd.Series(dow == exit_weekday, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["vol_ref"] = vol
    out["umbral_caida"] = -filtro_k * vol
    out["is_wed"] = is_wed.astype(float)
    out["is_exit_day"] = is_exit_day.astype(float)
    return out


def generate_signals(df, dia_salida, usar_filtro, filtro_n, filtro_k, vol_lookback):
    idx = df.index
    close = df["close"]
    n = len(df)

    dow = idx.dayofweek.to_numpy()

    # Última barra del miércoles (día_semana == 2)
    wed_last_mask = _last_bar_of_weekday_mask(idx, 2)

    # Día de salida: 4 (jueves) o 5 (viernes) -> weekday 3 (jue) o 4 (vie)
    salida_entera = int(round(dia_salida))
    salida_entera = min(max(salida_entera, 4), 5)
    exit_weekday = 3 if salida_entera == 4 else 4
    exit_last_mask = _last_bar_of_weekday_mask(idx, exit_weekday)

    # Filtro anti-liquidación: retorno de las últimas filtro_n barras (ya cerrado,
    # no incluye la barra actual en el futuro) no debe ser inferior a -filtro_k * std
    ret_n = close.pct_change(filtro_n)
    vol = close.pct_change().rolling(vol_lookback, min_periods=vol_lookback).std()
    umbral_caida = -filtro_k * vol

    filtro_ok = ret_n >= umbral_caida
    filtro_ok = filtro_ok.fillna(False)

    aplicar_filtro = usar_filtro >= 0.5

    entries_raw = pd.Series(wed_last_mask, index=idx)
    if aplicar_filtro:
        entries = entries_raw & filtro_ok
    else:
        entries = entries_raw

    exits = pd.Series(exit_last_mask, index=idx)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits