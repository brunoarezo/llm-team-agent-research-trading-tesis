import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_desplaz": (0.3, 3.0, "float"),
    "atr_period": (10, 30, "int"),
    "ma_filtro": (20, 100, "int"),
    "salida_barra": (1, 3, "int"),
}


def _session_id(df):
    # Identificador entero de sesion (dia), creciente, sin usar info futura:
    # solo depende de la fecha de la propia barra.
    dates = df.index.normalize()
    return pd.factorize(dates, sort=True)[0]


def indicators(df, umbral_desplaz, atr_period, ma_filtro, salida_barra):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    session_id = pd.Series(_session_id(df), index=df.index)

    # Barra de cierre de sesion: se identifica solo por la hora de la propia
    # barra (dato ya conocido al cerrarse), nunca comparando con la barra
    # siguiente. Para barras horarias de la sesion regular de EE.UU.
    # (9:30-16:00), la ultima barra horaria arranca a las 15:xx.
    es_cierre_sesion = (df.index.hour == 15).astype(int)
    es_cierre_sesion = pd.Series(es_cierre_sesion, index=df.index)

    # Precio tipico y VWAP intradia (cumulativo dentro de la sesion en curso,
    # usando solo barras ya cerradas hasta la actual inclusive).
    tp = (high + low + close) / 3.0
    tp_vol = tp * volume
    cum_tp_vol = tp_vol.groupby(session_id).cumsum()
    cum_vol = volume.groupby(session_id).cumsum()
    vwap_sesion = cum_tp_vol / cum_vol.replace(0, np.nan)

    # ATR de atr_period barras (rango verdadero medio), sin informacion futura.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Desplazamiento normalizado respecto al VWAP de sesion.
    desplazamiento = (close - vwap_sesion) / atr.replace(0, np.nan)

    # Filtro de regimen: media simple de ma_filtro barras (solo pasado).
    sma_filtro = close.rolling(window=ma_filtro, min_periods=ma_filtro).mean()

    # Numero de barra dentro de la sesion en curso (1 = primera barra del dia).
    bar_num_in_session = session_id.groupby(session_id).cumcount() + 1
    bar_num_in_session = pd.Series(bar_num_in_session.values, index=df.index)

    out = pd.DataFrame(
        {
            "vwap_sesion": vwap_sesion,
            "atr": atr,
            "desplazamiento": desplazamiento,
            "sma_filtro": sma_filtro,
            "es_cierre_sesion": es_cierre_sesion,
            "bar_num_in_session": bar_num_in_session,
            "session_id": session_id.values,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_desplaz, atr_period, ma_filtro, salida_barra):
    ind = indicators(df, umbral_desplaz, atr_period, ma_filtro, salida_barra)

    close = df["close"]
    session_id = ind["session_id"]

    regimen_ok = close > ind["sma_filtro"]
    condicion_desplazamiento = ind["desplazamiento"] < -umbral_desplaz
    es_cierre = ind["es_cierre_sesion"] == 1

    entry_candidate = es_cierre & condicion_desplazamiento & regimen_ok
    entry_candidate = entry_candidate.fillna(False)

    # Flag por sesion: si esa sesion genero una entrada en su barra de cierre.
    # (Se usa "max" dentro de la propia sesion, algo seguro porque solo se
    # aplicara a la sesion SIGUIENTE, que es estrictamente posterior).
    session_entry_flag = entry_candidate.groupby(session_id).transform("max")
    session_entry_map = session_entry_flag.groupby(session_id).first()

    # Para cada barra, se busca si la sesion INMEDIATAMENTE ANTERIOR
    # (session_id - 1) genero una entrada. Esa sesion ya esta completamente
    # cerrada respecto a la barra actual, por lo que no hay informacion futura.
    prev_session_id = session_id - 1
    prev_had_entry = prev_session_id.map(session_entry_map).fillna(False).astype(bool)

    bar_num = ind["bar_num_in_session"]
    exit_candidate = prev_had_entry & (bar_num == salida_barra)

    entries = entry_candidate.fillna(False)
    exits = exit_candidate.fillna(False)

    return entries, exits