import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_dia": (0.0005, 0.0075, "float"),
    "barras_antes_cierre": (1, 6, "int"),
    "hora_cierre_min": (900, 1020, "int"),
}


def indicators(df, umbral_dia, barras_antes_cierre, hora_cierre_min):
    idx = df.index
    minuto_dia = idx.hour * 60 + idx.minute
    fecha = idx.date

    grp = df.groupby(fecha)

    # Open del día: ya conocido desde que ocurre la primera barra de la
    # sesión; usarlo en barras posteriores del mismo día no adelanta
    # información, solo la propaga hacia adelante dentro del día.
    open_dia = grp["open"].transform("first")

    # Close de la última barra YA CERRADA (shift dentro de cada día, no
    # cruza al día anterior). En la primera barra del día queda en NaN.
    close_prev_cerrado = grp["close"].shift(1)

    ret_acum_dia = close_prev_cerrado / open_dia - 1

    # Minutos que faltan hasta el cierre programado de la sesión, medidos
    # desde el reloj (hora de calendario, no un dato de mercado futuro).
    minutos_hasta_cierre = hora_cierre_min - minuto_dia

    out = pd.DataFrame(
        {
            "open_dia": open_dia,
            "ret_acum_dia": ret_acum_dia,
            "minutos_hasta_cierre": minutos_hasta_cierre,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_dia, barras_antes_cierre, hora_cierre_min):
    ind = indicators(df, umbral_dia, barras_antes_cierre, hora_cierre_min)

    # La barra de salida es siempre la última de la sesión: la que termina
    # justo en el cierre (empieza 30 minutos antes, dura 30 minutos).
    objetivo_salida = 30
    # La barra de entrada empieza barras_antes_cierre * 30 minutos antes
    # del cierre (con barras_antes_cierre=2 -> empieza 60 minutos antes,
    # tal como plantea la idea).
    objetivo_entrada = 30 * barras_antes_cierre

    es_barra_entrada = ind["minutos_hasta_cierre"] == objetivo_entrada
    es_barra_salida = ind["minutos_hasta_cierre"] == objetivo_salida

    entries = es_barra_entrada & (ind["ret_acum_dia"] > umbral_dia)
    exits = es_barra_salida

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits