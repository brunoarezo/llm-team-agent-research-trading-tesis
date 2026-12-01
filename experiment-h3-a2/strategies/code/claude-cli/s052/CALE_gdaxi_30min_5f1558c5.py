import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_cierre": (0.55, 0.80, "float"),
    "ventana_mediana": (10, 40, "int"),
    "factor_rango_min": (0.8, 1.3, "float"),
    "hora_salida": (11, 13, "int"),
}


def _rango_barra_apertura(df):
    # Rango (high-low) de la primera barra de cada día (barra de 09:00)
    fecha = df.index.normalize()
    primera_barra_dia = ~fecha.duplicated(keep="first")
    rango = (df["high"] - df["low"]).where(primera_barra_dia)
    rango_ffill = rango.groupby(fecha).ffill()
    return rango_ffill, primera_barra_dia


def indicators(df, umbral_cierre, ventana_mediana, factor_rango_min, hora_salida):
    fecha = df.index.normalize()
    hora = df.index.hour
    minuto = df.index.minute

    rango_apertura, es_primera_barra = _rango_barra_apertura(df)

    close_apertura = df["close"].where(es_primera_barra).groupby(fecha).ffill()
    low_apertura = df["low"].where(es_primera_barra).groupby(fecha).ffill()
    high_apertura = df["high"].where(es_primera_barra).groupby(fecha).ffill()

    # posicion relativa del cierre dentro del rango de la barra de apertura
    pos_cierre = (close_apertura - low_apertura) / rango_apertura.replace(0, np.nan)

    # mediana historica (excluye el dia en curso) del rango de apertura,
    # calculada solo con datos ya cerrados (shift(1) sobre la serie diaria)
    rango_diario = rango_apertura.groupby(fecha).first()
    mediana_rango_hist = rango_diario.shift(1).rolling(
        window=ventana_mediana, min_periods=5
    ).median()
    mediana_rango_hist_bar = mediana_rango_hist.reindex(fecha).values
    mediana_rango_hist_bar = pd.Series(mediana_rango_hist_bar, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["rango_apertura"] = rango_apertura
    out["pos_cierre_apertura"] = pos_cierre
    out["mediana_rango_hist"] = mediana_rango_hist_bar
    out["low_apertura"] = low_apertura
    out["high_apertura"] = high_apertura
    out["hora"] = hora
    out["minuto"] = minuto
    out["es_primera_barra"] = es_primera_barra.astype(float)
    return out


def generate_signals(df, umbral_cierre, ventana_mediana, factor_rango_min, hora_salida):
    ind = indicators(df, umbral_cierre, ventana_mediana, factor_rango_min, hora_salida)
    fecha = df.index.normalize()

    # identificar la SEGUNDA barra del dia (barra siguiente a la de 09:00)
    orden_barra_dia = df.groupby(fecha).cumcount()
    es_segunda_barra = orden_barra_dia == 1

    condicion_cierre = ind["pos_cierre_apertura"] > umbral_cierre
    condicion_rango = ind["rango_apertura"] > (factor_rango_min * ind["mediana_rango_hist"])

    entries = es_segunda_barra & condicion_cierre & condicion_rango
    entries = entries.fillna(False)

    # salida por tiempo: cierre de la barra de la hora_salida:30
    salida_por_hora = (ind["hora"] == hora_salida) & (ind["minuto"] == 30)

    # salida por stop: precio (low actual) por debajo del minimo de la barra de apertura
    salida_por_stop = df["low"] < ind["low_apertura"]

    exits = (salida_por_hora | salida_por_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits