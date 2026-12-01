import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_ret": (0.0, 0.03, "float"),
    "frac_rango": (0.2, 0.8, "float"),
    "hora_cierre": (13, 20, "int"),
    "hold_bars": (1, 5, "int"),
}


def indicators(df, umbral_ret, frac_rango, hora_cierre, hold_bars):
    fecha = df.index.normalize()
    grp = df.groupby(fecha)

    # Open de la primera barra del día (siempre ocurrida en o antes de la barra actual)
    session_open = grp["open"].transform("first")

    # High/low acumulados de la sesión en curso (solo información ya conocida)
    session_high = grp["high"].cummax()
    session_low = grp["low"].cummin()

    ret_sesion = (df["close"] - session_open) / session_open
    rango = session_high - session_low
    umbral_inferior = session_low + frac_rango * rango

    # Hora de la barra actual: dato propio de la barra, no depende de barras futuras
    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "session_open": session_open,
            "session_high": session_high,
            "session_low": session_low,
            "rango_sesion": rango,
            "ret_sesion": ret_sesion,
            "umbral_inferior": umbral_inferior,
            "hora": hora,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_ret, frac_rango, hora_cierre, hold_bars):
    ind = indicators(df, umbral_ret, frac_rango, hora_cierre, hold_bars)

    # La barra "de cierre de sesión" se identifica únicamente por su propio horario
    # (dato de calendario conocido de antemano), nunca comparando con barras futuras.
    es_ultima_barra = ind["hora"] == hora_cierre

    cond_ret = ind["ret_sesion"] < -umbral_ret
    cond_rango_debil = df["close"] < ind["umbral_inferior"]

    entries = (es_ultima_barra & cond_ret & cond_rango_debil).fillna(False)
    entries = entries.astype(bool)

    # La salida se coloca hold_bars barras después de la entrada (desplazamiento
    # positivo = hacia el futuro, no usa información no disponible en el momento
    # de generar la señal de entrada).
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits