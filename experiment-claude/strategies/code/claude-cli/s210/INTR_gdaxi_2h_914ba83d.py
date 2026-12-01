import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.001, 0.012, "float"),
    "tendencia_n": (10, 60, "int"),
    "hold_bars": (1, 4, "int"),
    "barras_pre": (1, 4, "int"),
}


def _sesion_info(idx):
    """Devuelve para cada barra: la fecha de sesión, la posición ordinal
    dentro de la sesión (0 = apertura) y el número de barras de la sesión
    que preceden a la actual (barras ya cerradas antes de esta)."""
    fechas = idx.normalize()
    dias = pd.Series(fechas, index=idx)
    pos_en_dia = dias.groupby(dias.values).cumcount()
    return dias, pos_en_dia


def indicators(df, umbral_ret, tendencia_n, hold_bars, barras_pre):
    idx = df.index
    dias, pos_en_dia = _sesion_info(idx)

    close = df["close"]
    open_ = df["open"]

    # Apertura de la sesión de cada barra (primer open del día, sin usar futuro:
    # se toma el open de la propia barra de apertura, que ya está fijado en el momento
    # en que se forma esa barra y es conocido de ante mano para las barras siguientes).
    apertura_dia = open_.groupby(dias.values).transform("first")

    # Retorno acumulado desde la apertura hasta el cierre de la barra ANTERIOR
    # (barras ya cerradas de la sesión en curso, sin incluir la barra actual).
    ret_acum_prev = (close.shift(1) / apertura_dia) - 1.0
    # Solo tiene sentido si ya hay al menos una barra cerrada en el día.
    ret_acum_prev = ret_acum_prev.where(pos_en_dia >= 1)

    # Media móvil de tendencia sobre cierres ya cerrados (no incluye la barra actual).
    sma_tendencia = close.shift(1).rolling(tendencia_n, min_periods=tendencia_n).mean()

    # Posición ordinal dentro de la sesión, para ubicar la barra que abre
    # la ventana de solapamiento (barras_pre barras después de la apertura).
    pos_en_dia_ind = pos_en_dia.astype(float)

    out = pd.DataFrame(index=idx)
    out["ret_acum_prev"] = ret_acum_prev
    out["sma_tendencia"] = sma_tendencia
    out["pos_en_dia"] = pos_en_dia_ind
    out["apertura_contenida"] = ret_acum_prev.abs() <= umbral_ret
    out["sobre_tendencia"] = close > sma_tendencia
    return out


def generate_signals(df, umbral_ret, tendencia_n, hold_bars, barras_pre):
    ind = indicators(df, umbral_ret, tendencia_n, hold_bars, barras_pre)

    idx = df.index
    dias, pos_en_dia = _sesion_info(idx)

    # La barra que abre la ventana de solapamiento europeo-americano es la
    # barra número `barras_pre` de la sesión (0-indexada): las barras_pre
    # primeras barras son la sesión europea previa, y esta es la primera
    # tras esa fase, coincidiendo con la llegada de liquidez americana.
    es_barra_entrada = pos_en_dia == barras_pre

    entries = (
        es_barra_entrada
        & ind["apertura_contenida"].fillna(False)
        & ind["sobre_tendencia"].fillna(False)
    )
    entries = entries.fillna(False)

    # Salida por tiempo: hold_bars barras después de la entrada.
    exits = entries.shift(hold_bars).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits