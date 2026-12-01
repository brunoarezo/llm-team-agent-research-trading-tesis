import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "thr_conc": (0.2, 0.9, "float"),
    "pos_max": (0.3, 0.8, "float"),
    "hold_bars": (3, 6, "int"),
}


def indicators(df, thr_conc, pos_max, hold_bars):
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    close = df["close"]

    rango = high - low
    amplitud_media = rango.rolling(window=100, min_periods=100).mean()

    concesion = (close - open_) / amplitud_media
    pos_cierre = (close - low) / rango.replace(0, np.nan)

    hora_broker = df.index.hour
    es_hora_17 = pd.Series(hora_broker == 17, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["amplitud_media"] = amplitud_media
    out["concesion"] = concesion
    out["pos_cierre"] = pos_cierre
    out["es_hora_17"] = es_hora_17
    return out


def generate_signals(df, thr_conc, pos_max, hold_bars):
    ind = indicators(df, thr_conc, pos_max, hold_bars)

    rango = ind["rango"]
    concesion = ind["concesion"]
    pos_cierre = ind["pos_cierre"]
    es_hora_17 = ind["es_hora_17"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_ = df["open"].values
    close = df["close"].values
    rango_v = rango.values
    conc_v = concesion.values
    posc_v = pos_cierre.values
    hora17_v = es_hora_17.values
    fecha = df.index.date

    idx = df.index

    cond_rango = rango_v > 0
    cond_conc = conc_v <= -thr_conc
    cond_pos = posc_v <= pos_max

    candidato = hora17_v & cond_rango & cond_conc & cond_pos
    candidato = np.where(np.isnan(conc_v) | np.isnan(posc_v), False, candidato)

    i = 0
    ultima_jornada_con_entrada = None
    en_posicion = False
    idx_salida_min = -1

    while i < n:
        if not en_posicion and candidato[i]:
            jornada = fecha[i]
            if jornada != ultima_jornada_con_entrada:
                entries.iloc[i] = True
                ultima_jornada_con_entrada = jornada
                open_entrada = open_[i]

                limite = min(i + hold_bars, n - 1)
                salida_idx = limite
                j = i + 1
                while j <= limite:
                    if close[j] >= open_entrada:
                        salida_idx = j
                        break
                    j += 1

                exits.iloc[salida_idx] = True
                en_posicion = True
                idx_salida_min = salida_idx
        elif en_posicion and i >= idx_salida_min:
            en_posicion = False
        i += 1

    return entries, exits