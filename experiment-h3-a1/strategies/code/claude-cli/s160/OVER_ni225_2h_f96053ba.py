import pandas as pd
import numpy as np
import math

# Estrategia: prima overnight del Nikkei (ni225), comprada al cierre de la
# sesión de contado de Tokio y liquidada en la reapertura de la sesión
# siguiente.
#
# Corrección respecto al intento anterior: la detección de "barra de cierre
# de sesión" ya NO se infiere comparando la barra actual con la siguiente
# (eso exigía conocer si habría o no una barra futura ese mismo día, es
# decir, información del futuro). Ahora la barra de cierre y la barra de
# apertura de sesión se identifican EXCLUSIVAMENTE por la hora de la propia
# marca temporal de la barra actual (df.index.hour), que ya es conocida en
# el instante en que esa barra cierra. Del mismo modo, el retorno "intradía
# en curso" usado como filtro de pánico se calcula con groupby(...).transform
# ("first"), que siempre toma el valor de la barra MÁS TEMPRANA del mismo día
# (igual o anterior a la barra actual), nunca uno posterior.

PARAM_SPACE = {
    "hora_cierre": (11, 17, "int"),     # hora de la barra que cierra la sesión de contado de Tokio
    "hora_apertura": (5, 11, "int"),    # hora de la barra que reabre la sesión japonesa siguiente
    "ret_floor": (0.5, 5.0, "float"),   # umbral (%) del filtro de no-pánico intradía
}


def indicators(df, hora_cierre, hora_apertura, ret_floor):
    hour = df.index.hour

    # Agrupación puramente calendárica (conocida de antemano, no depende de
    # datos futuros): cada barra sabe a qué día natural pertenece en el
    # instante en que se forma.
    date_grp = df.index.normalize()

    # "first" toma siempre el valor de la barra más temprana del día, es
    # decir, igual o anterior a la barra actual dentro del mismo grupo.
    # Nunca recoge un valor de una barra posterior -> no hay fuga de futuro.
    session_open_close = df.groupby(date_grp)["close"].transform("first")

    # Retorno de la sesión japonesa en curso: cierre actual frente al cierre
    # de la barra de apertura de esa misma sesión (ya conocida).
    session_ret_pct = (df["close"] / session_open_close - 1.0) * 100.0

    is_close_bar = (hour == hora_cierre).astype(int)
    is_open_bar = (hour == hora_apertura).astype(int)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["session_open_close"] = session_open_close
    out["session_ret_pct"] = session_ret_pct
    out["is_close_bar"] = is_close_bar
    out["is_open_bar"] = is_open_bar
    return out


def generate_signals(df, hora_cierre, hora_apertura, ret_floor):
    ind = indicators(df, hora_cierre, hora_apertura, ret_floor)

    # Filtro de no-pánico: no comprar si la sesión japonesa en curso ya
    # cayó más de ret_floor% (dislocación que probablemente se prolongue
    # de noche en vez de revertir).
    no_panic = ind["session_ret_pct"] > (-ret_floor)

    # Entrada incondicional (salvo filtro) en la barra que cierra la sesión
    # de contado de Tokio.
    entries = (ind["is_close_bar"] == 1) & no_panic

    # Salida en la barra que reabre la sesión japonesa siguiente.
    exits = ind["is_open_bar"] == 1

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits