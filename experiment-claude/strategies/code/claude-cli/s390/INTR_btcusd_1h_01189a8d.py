import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "caida_barras": (3, 24, "int"),
    "umbral_caida": (1.0, 4.0, "float"),
    "vol_ventana": (24, 200, "int"),
    "ma_larga": (50, 400, "int"),
    "hold_barras": (6, 72, "int"),
}

_STOP_BARRAS = 12  # barras usadas para el stop de salida (fijo, no es parámetro libre)


def _weekend_mask(idx):
    # Tramo de baja liquidez de fin de semana: sabado completo (dow=5)
    # y domingo hasta la reapertura de mercados tradicionales (dow=6,
    # se considera todo el domingo ya que los mercados reabren el lunes).
    dow = idx.dayofweek
    return (dow == 5) | (dow == 6)


def indicators(df, caida_barras, umbral_caida, vol_ventana, ma_larga, hold_barras):
    close = df["close"]

    ret_barra = close.pct_change()
    vol_rolling = ret_barra.rolling(vol_ventana, min_periods=vol_ventana).std()

    ret_acum = close.pct_change(caida_barras)

    caida_normalizada = ret_acum / vol_rolling

    ma_larga_serie = close.rolling(ma_larga, min_periods=ma_larga).mean()

    es_fin_semana = pd.Series(_weekend_mask(df.index), index=df.index)

    out = pd.DataFrame({
        "ret_barra": ret_barra,
        "vol_rolling": vol_rolling,
        "ret_acum": ret_acum,
        "caida_normalizada": caida_normalizada,
        "ma_larga": ma_larga_serie,
        "es_fin_semana": es_fin_semana,
    }, index=df.index)

    return out


def generate_signals(df, caida_barras, umbral_caida, vol_ventana, ma_larga, hold_barras):
    close = df["close"]
    ind = indicators(df, caida_barras, umbral_caida, vol_ventana, ma_larga, hold_barras)

    caida_normalizada = ind["caida_normalizada"]
    ma_larga_serie = ind["ma_larga"]
    es_fin_semana = ind["es_fin_semana"]

    tendencia_alcista = close > ma_larga_serie
    caida_desproporcionada = caida_normalizada < -umbral_caida

    entries_raw = es_fin_semana & caida_desproporcionada & tendencia_alcista
    entries_raw = entries_raw.fillna(False)

    stop_nivel = close.rolling(_STOP_BARRAS, min_periods=_STOP_BARRAS).min().shift(1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entries_vals = entries_raw.to_numpy()
    close_vals = close.to_numpy()
    stop_vals = stop_nivel.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    barras_en_pos = 0
    stop_ref = np.nan

    for i in range(n):
        if in_position:
            barras_en_pos += 1
            salida_tiempo = barras_en_pos >= hold_barras
            salida_stop = (not math.isnan(stop_ref)) and (close_vals[i] < stop_ref)
            if salida_tiempo or salida_stop:
                exits_out[i] = True
                in_position = False
                barras_en_pos = 0
                stop_ref = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            entries_out[i] = True
            in_position = True
            barras_en_pos = 0
            stop_ref = stop_vals[i]

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits