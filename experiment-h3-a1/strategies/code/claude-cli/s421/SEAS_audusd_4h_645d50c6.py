import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "vent_debilidad": (2, 20, "int"),
    "vent_media": (10, 80, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, dia_entrada, vent_debilidad, vent_media, hold_bars):
    close = df["close"]

    # Retorno acumulado de las ultimas `vent_debilidad` barras, ya cerradas
    # y desplazadas una barra para no usar la barra actual en su propio calculo.
    ret_acum = close.pct_change(vent_debilidad).shift(1)

    # Media móvil de `vent_media` barras, desplazada una barra (solo info pasada).
    media = close.rolling(vent_media).mean().shift(1)

    # Cierre previo (ya cerrado) para comparar contra la media.
    cierre_prev = close.shift(1)

    dist_a_media = cierre_prev - media

    out = pd.DataFrame(index=df.index)
    out["ret_acum_debilidad"] = ret_acum
    out["media_movil"] = media
    out["cierre_prev"] = cierre_prev
    out["dist_a_media"] = dist_a_media
    return out


def generate_signals(df, dia_entrada, vent_debilidad, vent_media, hold_bars):
    ind = indicators(df, dia_entrada, vent_debilidad, vent_media, hold_bars)

    dia_semana = df.index.dayofweek
    es_dia_entrada = pd.Series(dia_semana == dia_entrada, index=df.index)

    debilidad_previa = ind["ret_acum_debilidad"] < 0
    por_debajo_media = ind["dist_a_media"] < 0

    entries_raw = es_dia_entrada & debilidad_previa & por_debajo_media
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    media = ind["media_movil"].values

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            supera_media = (not np.isnan(media[i])) and (close[i - 1] > media[i]) if i > 0 else False
            if barras_en_posicion >= hold_bars or supera_media:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
            continue

        if entries_raw.iloc[i]:
            entries.iloc[i] = True
            en_posicion = True
            barras_en_posicion = 0

    return entries, exits