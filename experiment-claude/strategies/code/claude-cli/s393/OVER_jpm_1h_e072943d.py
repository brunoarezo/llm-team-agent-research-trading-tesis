import pandas as pd
import numpy as np

PARAM_SPACE = {
    "barras_antes_cierre": (0, 2, "int"),
    "umbral_debilidad": (-1.5, 0.5, "float"),
    "vent_vol": (10, 90, "int"),
    "hold_barras": (1, 4, "int"),
}

# Número fijo de barras de 1h por sesión regular americana (9:30-16:00 ~ 7 barras).
_N_BARRAS_SESION = 7


def _barra_en_dia(df):
    # Posición (1-indexada) de la barra dentro de su sesión, contada desde el
    # inicio del día. Es un conteo acumulado "hacia adelante" que solo usa
    # información ya transcurrida (no requiere conocer cuántas barras tendrá
    # el día en total), por lo que no hay fuga de información futura.
    fechas = pd.Series(df.index.date, index=df.index)
    return fechas.groupby(fechas).cumcount() + 1


def indicators(df, barras_antes_cierre, umbral_debilidad, vent_vol, hold_barras):
    fechas = pd.Series(df.index.date, index=df.index)

    barra_en_dia = _barra_en_dia(df)

    # Apertura de la sesión en curso: primer "open" de cada día, propagado
    # hacia adelante dentro del mismo día (solo usa barras ya cerradas del
    # propio día, nunca barras futuras).
    apertura_sesion = df.groupby(fechas)["open"].transform("first")

    # Retorno acumulado de la sesión en curso hasta la barra actual (cierre
    # actual vs apertura de la sesión), con barras ya cerradas únicamente.
    ret_sesion_actual = df["close"] / apertura_sesion - 1.0

    # Volatilidad de referencia: desviación típica de los retornos diarios
    # (cierre a cierre) de los últimos `vent_vol` días COMPLETOS, desplazada
    # un día para no usar el retorno del día en curso (todavía incompleto).
    cierre_diario = df["close"].groupby(fechas).last()
    ret_diario = cierre_diario.pct_change()
    vol_diaria = ret_diario.rolling(vent_vol).std().shift(1)

    vol_prev = fechas.map(vol_diaria)
    vol_prev = vol_prev.replace(0.0, np.nan)

    ret_sesion_std = ret_sesion_actual / vol_prev

    out = pd.DataFrame(index=df.index)
    out["barra_en_dia"] = barra_en_dia
    out["ret_sesion_actual"] = ret_sesion_actual
    out["vol_diaria_prev"] = vol_prev
    out["ret_sesion_std"] = ret_sesion_std
    return out


def generate_signals(df, barras_antes_cierre, umbral_debilidad, vent_vol, hold_barras):
    ind = indicators(df, barras_antes_cierre, umbral_debilidad, vent_vol, hold_barras)

    barra_en_dia = ind["barra_en_dia"]
    ret_sesion_std = ind["ret_sesion_std"]

    barra_entrada = _N_BARRAS_SESION - barras_antes_cierre

    entries = (barra_en_dia == barra_entrada) & (ret_sesion_std < umbral_debilidad)
    entries = entries.fillna(False)

    # Salida incondicional al cierre de la barra `hold_barras`-ésima desde la
    # apertura de la sesión (solo surte efecto si hay posición abierta).
    exits = (barra_en_dia == hold_barras)
    exits = exits.fillna(False)

    return entries, exits