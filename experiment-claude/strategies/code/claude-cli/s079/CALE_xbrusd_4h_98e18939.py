import pandas as pd
import numpy as np

PARAM_SPACE = {
    # Indice (0..5) sobre los slots horarios de 4h realmente presentes en los
    # datos; evita fijar una hora "de calendario" que podría no existir en la
    # rejilla de barras del instrumento (causa típica de "nunca dispara").
    "hora_entrada": (0, 5, "int"),
    # Barras (de 4h) que se mantiene la posición tras la entrada.
    "hold_bars": (2, 18, "int"),
    # Umbral mínimo (en %) de caída acumulada desde el cierre del viernes
    # anterior para considerar el arranque de semana "débil". 0.0 equivale a
    # simplemente "retorno negativo".
    "umbral_retorno": (0.0, 3.0, "float"),
}


def _retorno_acumulado_desde_viernes(df):
    """Serie continua y causal: retorno % desde el último cierre de viernes
    conocido (semana anterior) hasta la barra YA CERRADA anterior a la
    actual. No usa la barra en curso ni información futura."""
    close = df["close"]
    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Cierre de viernes, propagado hacia adelante (ffill): solo usa datos
    # pasados/actuales, nunca futuros. En cualquier barra de lunes/martes/
    # miércoles, esto equivale al cierre del viernes de la semana previa.
    es_viernes = dow == 4
    cierre_viernes = close.where(es_viernes).ffill()

    # Precio "materializado" = cierre de la barra anterior (ya cerrada),
    # nunca el de la barra en curso.
    precio_previo = close.shift(1)

    retorno = (precio_previo - cierre_viernes) / cierre_viernes * 100.0
    return retorno, cierre_viernes, dow


def indicators(df, hora_entrada, hold_bars, umbral_retorno):
    retorno, cierre_viernes, dow = _retorno_acumulado_desde_viernes(df)
    hour = pd.Series(df.index.hour, index=df.index)

    horas_disponibles = sorted(pd.unique(df.index.hour))
    n_horas = max(len(horas_disponibles), 1)
    hora_objetivo = horas_disponibles[int(hora_entrada) % n_horas]

    out = pd.DataFrame(index=df.index)
    out["retorno_acumulado_pct"] = retorno
    out["cierre_viernes_prev"] = cierre_viernes
    out["dow"] = dow
    out["hour"] = hour
    out["hora_objetivo"] = hora_objetivo
    out["umbral_retorno"] = umbral_retorno
    # hold_bars no genera una serie continua propia (solo desplaza la
    # salida), pero se expone igualmente para trazabilidad del parámetro.
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, hora_entrada, hold_bars, umbral_retorno):
    ind = indicators(df, hora_entrada, hold_bars, umbral_retorno)

    es_miercoles = ind["dow"] == 2
    es_hora_objetivo = ind["hour"] == ind["hora_objetivo"]
    retorno = ind["retorno_acumulado_pct"]

    arranque_debil = retorno < -abs(umbral_retorno)
    condiciones_ok = retorno.notna()

    entries = (es_miercoles & es_hora_objetivo & arranque_debil & condiciones_ok).fillna(False)
    entries = entries.astype(bool)

    # Salida fija hold_bars barras después de cada entrada (mismo desfase en
    # número de barras, sin depender de niveles de precio ni de fechas).
    exits = entries.shift(int(hold_bars), fill_value=False).astype(bool)

    return entries, exits