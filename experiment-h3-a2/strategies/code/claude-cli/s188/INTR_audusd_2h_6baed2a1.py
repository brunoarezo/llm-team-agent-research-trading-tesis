import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_objetivo": (0, 4, "int"),   # 0=lunes ... 4=viernes
    "hora_entrada": (0, 6, "int"),   # hora (UTC) de arranque de la sesión asiática
    "ult_n": (10, 60, "int"),        # nº de sesiones previas para la mediana de tics
    "hold_bars": (1, 8, "int"),      # barras de 2h que se mantiene la posición
    "vol_mult": (0.5, 2.0, "float"), # multiplicador sobre la mediana de tics exigida
}


def _target_hour_mask(df, hora_entrada):
    # El timeframe es de 2h, así que las barras solo caen en horas de una
    # única paridad (todas pares o todas impares) dependiendo de cómo estén
    # alineadas las velas del proveedor de datos. Comprobar el par
    # {hora_entrada, hora_entrada+1} garantiza capturar la barra real de
    # arranque de sesión sin depender de esa alineación, y como mucho una
    # de las dos horas existe de verdad en el índice, así que no hay doble
    # disparo por día.
    hour = df.index.hour
    h1 = hora_entrada % 24
    h2 = (hora_entrada + 1) % 24
    return pd.Series((hour == h1) | (hour == h2), index=df.index)


def indicators(df, dia_objetivo, hora_entrada, ult_n, hold_bars, vol_mult):
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)
    is_target_hour = _target_hour_mask(df, hora_entrada)

    # Serie de volumen (tics) restringida a las barras de arranque de sesión.
    hour_vol = df["volume"].where(is_target_hour)

    # Mediana de tics de las ult_n sesiones previas en esa misma hora,
    # calculada solo sobre la subserie de barras de esa hora y desplazada
    # una posición para excluir la barra actual (sin fuga de información).
    hour_vol_only = hour_vol.dropna()
    median_on_hour = hour_vol_only.rolling(ult_n, min_periods=ult_n).median().shift(1)
    median_vol = median_on_hour.reindex(df.index).ffill()

    threshold_vol = median_vol * vol_mult

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hour"] = hour
    out["is_target_hour"] = is_target_hour.astype(int)
    out["volume_tics"] = df["volume"]
    out["median_vol_hora"] = median_vol
    out["threshold_vol"] = threshold_vol
    return out


def generate_signals(df, dia_objetivo, hora_entrada, ult_n, hold_bars, vol_mult):
    ind = indicators(df, dia_objetivo, hora_entrada, ult_n, hold_bars, vol_mult)

    is_day = ind["dow"] == dia_objetivo
    is_hour = ind["is_target_hour"] == 1
    vol_ok = df["volume"] > ind["threshold_vol"]

    entries = (is_day & is_hour & vol_ok).fillna(False).astype(bool)
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits