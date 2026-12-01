import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (12, 17, "int"),      # hora (0-23) de la barra que coincide con el cierre de la sesión de contado japonesa
    "hora_apertura": (7, 11, "int"),     # hora (0-23) de la barra que coincide con la reapertura de la sesión siguiente
    "n_regimen": (100, 1000, "int"),     # ventana SMA sobre barras de 1h para el filtro de régimen (~varios meses)
}


def indicators(df, hora_cierre, hora_apertura, n_regimen):
    close = df["close"]
    idx = df.index

    is_open_bar = (idx.hour == hora_apertura)
    is_close_bar = (idx.hour == hora_cierre)

    day_key = idx.normalize()

    # Valor de cierre en la barra de apertura declarada, propagado hacia
    # adelante SOLO dentro del mismo día (nunca hacia atrás -> sin lookahead).
    open_val = close.where(is_open_bar)
    open_of_day = open_val.groupby(day_key).ffill()

    # Retorno de la sesión japonesa desde la apertura declarada hasta la
    # barra actual. Solo se interpreta en la barra de cierre declarada.
    session_return = (close - open_of_day) / open_of_day

    sma_regimen = close.rolling(n_regimen, min_periods=n_regimen).mean()
    dist_to_sma = close - sma_regimen

    out = pd.DataFrame(index=idx)
    out["open_of_day"] = open_of_day
    out["session_return"] = session_return
    out["sma_regimen"] = sma_regimen
    out["dist_to_sma"] = dist_to_sma
    out["is_open_bar"] = is_open_bar.astype(int)
    out["is_close_bar"] = is_close_bar.astype(int)
    return out


def generate_signals(df, hora_cierre, hora_apertura, n_regimen):
    ind = indicators(df, hora_cierre, hora_apertura, n_regimen)

    is_close_bar = ind["is_close_bar"].astype(bool)
    is_open_bar = ind["is_open_bar"].astype(bool)

    jornada_perdedora = ind["session_return"] < 0
    regimen_no_bajista = df["close"] > ind["sma_regimen"]

    entries = (is_close_bar & jornada_perdedora & regimen_no_bajista).fillna(False)
    exits = is_open_bar.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits