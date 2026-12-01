import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "rango_mult": (0.5, 2.0, "float"),
    "barras_antes_cierre": (0, 3, "int"),
    "tercio_umbral": (0.2, 0.8, "float"),
}


def _session_levels(df):
    dias = df.index.normalize()
    grp = pd.Series(df["high"].values, index=df.index).groupby(dias)
    high_dia = grp.cummax()
    grp2 = pd.Series(df["low"].values, index=df.index).groupby(dias)
    low_dia = grp2.cummin()
    return dias, high_dia, low_dia


def indicators(df, atr_n, rango_mult, barras_antes_cierre, tercio_umbral):
    dias, high_dia, low_dia = _session_levels(df)

    rango_parcial = (high_dia - low_dia).astype(float)

    dias_series = pd.Series(dias, index=df.index)
    es_ultima_barra_dia = dias_series != dias_series.shift(-1)
    es_ultima_barra_dia = es_ultima_barra_dia.fillna(True)

    rango_final_dia = rango_parcial.where(es_ultima_barra_dia).ffill()
    rango_final_dia_prev = rango_final_dia.shift(1)

    media_rango = rango_final_dia_prev.rolling(atr_n, min_periods=atr_n).mean()

    rango_actual_vs_media = rango_parcial / media_rango

    rango_total_dia = (high_dia - low_dia).replace(0, np.nan)
    posicion_en_rango = (df["close"] - low_dia) / rango_total_dia

    out = pd.DataFrame(index=df.index)
    out["rango_parcial"] = rango_parcial
    out["media_rango_previa"] = media_rango
    out["rango_actual_vs_media"] = rango_actual_vs_media
    out["posicion_en_rango"] = posicion_en_rango
    return out


def generate_signals(df, atr_n, rango_mult, barras_antes_cierre, tercio_umbral):
    ind = indicators(df, atr_n, rango_mult, barras_antes_cierre, tercio_umbral)

    n = len(df)
    dias = df.index.normalize()
    dias_series = pd.Series(dias, index=df.index)

    conteo_desde_fin_dia = dias_series.groupby(dias_series).cumcount(ascending=False)
    es_barra_entrada = conteo_desde_fin_dia == barras_antes_cierre

    rango_ok = ind["rango_actual_vs_media"] < rango_mult
    posicion_ok = ind["posicion_en_rango"] > tercio_umbral

    entries = (es_barra_entrada & rango_ok & posicion_ok).fillna(False)

    cambio_dia = dias_series != dias_series.shift(1)
    cambio_dia.iloc[0] = False

    entries_idx = np.flatnonzero(entries.values)
    exits = pd.Series(False, index=df.index)

    dias_arr = dias_series.values
    n_len = len(df)
    for i in entries_idx:
        dia_entrada = dias_arr[i]
        j = i + 1
        salida_idx = None
        while j < n_len:
            if dias_arr[j] != dia_entrada:
                salida_idx = j
                break
            j += 1
        if salida_idx is not None:
            exits.iloc[salida_idx] = True
        elif i == n_len - 1:
            pass

    entries = entries & ~exits

    return entries, exits