import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 20, "int"),
    "rango_mult": (0.5, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (5, 24, "int"),
}


def _session_range(df, hora_cierre):
    """Rango verdadero (high-low) de cada sesion de contado, disponible
    solo a partir de la ultima barra de esa sesion (hora == hora_cierre)."""
    fecha = df.index.normalize()
    sess_high = df.groupby(fecha)["high"].cummax()
    sess_low = df.groupby(fecha)["low"].cummin()
    return sess_high - sess_low


def indicators(df, hora_cierre, rango_mult, atr_n, hold_bars):
    hora = df.index.hour
    fecha = df.index.normalize()

    rango_sesion_parcial = _session_range(df, hora_cierre)

    # Rango final de la sesion: el valor acumulado en la barra de cierre,
    # propagado hacia adelante hasta que arranca la sesion siguiente.
    es_barra_cierre = hora == hora_cierre
    rango_final_en_cierre = rango_sesion_parcial.where(es_barra_cierre)
    rango_sesion_dia = rango_final_en_cierre.groupby(fecha).ffill()

    # ATR diario aproximado a partir del rango de sesion ya cerrado
    # (dato del dia t solo queda fijo desde la barra de cierre de t).
    rango_por_dia = rango_final_en_cierre.dropna()
    atr_diario = rango_por_dia.rolling(atr_n, min_periods=atr_n).mean()
    # Se propaga el ATR (calculado con dias PREVIOS al ultimo cierre) hacia
    # adelante barra a barra, sin usar el rango del dia en curso.
    atr_prev = atr_diario.shift(1).reindex(df.index, method="ffill")

    ratio_rango_atr = rango_sesion_dia / atr_prev

    out = pd.DataFrame(index=df.index)
    out["rango_sesion_dia"] = rango_sesion_dia
    out["atr_prev"] = atr_prev
    out["ratio_rango_atr"] = ratio_rango_atr
    out["es_barra_cierre"] = es_barra_cierre.astype(int)
    return out


def generate_signals(df, hora_cierre, rango_mult, atr_n, hold_bars):
    ind = indicators(df, hora_cierre, rango_mult, atr_n, hold_bars)

    condicion_rango = ind["ratio_rango_atr"] < rango_mult
    entra_en_cierre = ind["es_barra_cierre"].astype(bool)

    entries = (entra_en_cierre & condicion_rango).fillna(False)

    # Salida fija: hold_bars barras despues de cada entrada (posicion cerrada
    # en la reapertura de la sesion siguiente, sin condicion discrecional).
    exits = pd.Series(False, index=df.index)
    idx_entradas = np.flatnonzero(entries.to_numpy())
    n = len(df)
    idx_salidas = idx_entradas + hold_bars
    idx_salidas = idx_salidas[idx_salidas < n]
    exits.iloc[idx_salidas] = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)
    return entries, exits