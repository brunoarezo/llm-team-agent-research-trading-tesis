import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (10, 15, "int"),
    "hold_bars": (1, 6, "int"),
    "vol_max": (1.2, 3.5, "float"),
    "atr_periodo": (10, 30, "int"),
}


def indicators(df, hora_entrada, hold_bars, vol_max, atr_periodo):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    fecha = df.index.normalize()
    tr_por_dia = pd.Series(tr.values, index=df.index).groupby(fecha).transform("max")

    dias_unicos = pd.Series(fecha, index=df.index)
    rango_diario = tr_por_dia.groupby(dias_unicos).first()
    rango_diario_media = rango_diario.rolling(atr_periodo, min_periods=atr_periodo).mean()

    rango_diario_ayer = rango_diario.shift(1)
    media_ayer = rango_diario_media.shift(1)

    ratio_dia_anterior = (rango_diario_ayer / media_ayer).reindex(fecha)
    ratio_dia_anterior.index = df.index

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["hora"] = df.index.hour
    out["ratio_vol_dia_anterior"] = ratio_dia_anterior
    return out


def generate_signals(df, hora_entrada, hold_bars, vol_max, atr_periodo):
    ind = indicators(df, hora_entrada, hold_bars, vol_max, atr_periodo)
    hora = ind["hora"]
    ratio = ind["ratio_vol_dia_anterior"]

    es_dia_habil = df.index.dayofweek < 5

    filtro_vol = (ratio <= vol_max) | ratio.isna()

    entradas = (hora == hora_entrada) & es_dia_habil & filtro_vol

    hora_salida = (hora_entrada + hold_bars) % 24
    salidas = (hora == hora_salida) & es_dia_habil

    entradas = entradas.fillna(False)
    salidas = salidas.fillna(False)

    return entradas, salidas