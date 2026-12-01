import pandas as pd
import numpy as np

PARAM_SPACE = {
    # Hora (columna hour del índice) que identifica la barra de cierre de la
    # sesión regular. Con barras horarias de qqq la sesión 9:30-16:00 ET deja
    # su última barra completa etiquetada con la hora de inicio 15 (15:00-16:00).
    # Se deja un rango amplio para no fijar el valor a mano.
    "ultima_hora_sesion": (13, 16, "int"),
    # Umbral de caída intradía (en %) de la sesión en curso, medido con datos
    # ya materializados (apertura de la primera barra del día vs. cierre de la
    # última). Si la caída supera este umbral en valor absoluto, no se entra.
    "umbral_caida": (0.5, 5.0, "float"),
}


def _fecha_y_apertura_dia(df):
    # Agrupa por fecha calendario (sin hora) usando solo información ya
    # conocida en cada barra: la apertura de la primera barra del día.
    fechas = df.index.normalize()
    apertura_dia = df.groupby(fechas)["open"].transform("first")
    return fechas, apertura_dia


def indicators(df, ultima_hora_sesion, umbral_caida):
    fechas, apertura_dia = _fecha_y_apertura_dia(df)

    # Retorno de la sesión en curso hasta la barra actual (apertura del día
    # frente al cierre de la barra actual). En la última barra del día esto
    # es el retorno completo de la sesión regular; en barras intermedias es
    # un valor parcial, pero nunca usa información futura.
    retorno_sesion_pct = (df["close"] / apertura_dia - 1.0) * 100.0

    hora_barra = pd.Series(df.index.hour, index=df.index, dtype=float)

    es_ultima_barra_sesion = (hora_barra == float(ultima_hora_sesion)).astype(float)

    out = pd.DataFrame(
        {
            "apertura_dia": apertura_dia,
            "retorno_sesion_pct": retorno_sesion_pct,
            "hora_barra": hora_barra,
            "es_ultima_barra_sesion": es_ultima_barra_sesion,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ultima_hora_sesion, umbral_caida):
    ind = indicators(df, ultima_hora_sesion, umbral_caida)

    es_ultima_barra = ind["es_ultima_barra_sesion"] > 0.5

    # Filtro de cola izquierda: no entrar si la caída de la sesión (ya
    # materializada al llegar a la última barra) supera el umbral.
    filtro_caida_ok = ind["retorno_sesion_pct"] >= -float(umbral_caida)

    entradas = (es_ultima_barra & filtro_caida_ok).fillna(False)

    # Salida en la barra siguiente (primera barra de la sesión próxima).
    # Al usar barras horarias solo de sesión regular, la barra inmediatamente
    # posterior a la última barra de un día es, por construcción, la primera
    # barra del siguiente día hábil. shift(1) usa solo información pasada
    # (la señal de entrada ya generada), no información futura.
    salidas = entradas.shift(1).fillna(False)

    entradas = entradas.astype(bool)
    salidas = salidas.astype(bool)

    return entradas, salidas