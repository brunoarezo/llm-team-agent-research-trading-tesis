import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_dias": (10, 60, "int"),
    "rango_pct": (0.1, 0.9, "float"),
    "hora_cierre": (13, 21, "int"),
}


def _agregados_diarios(df, lookback_dias, rango_pct):
    """
    Calcula, para cada barra horaria, los valores de la jornada D-1
    (ya cerrada) que resultan relevantes para la decisión de la jornada D:
      - rango verdadero de D-1 (high-low)
      - percentil móvil (rango_pct) de los rangos diarios de las
        `lookback_dias` jornadas terminadas en D-1
      - cierre de D-1
      - media móvil de `lookback_dias` cierres terminada en D-1

    Todo se desplaza un día completo (shift(1) sobre la serie diaria) antes
    de proyectarse sobre las barras de la jornada D, de modo que ninguna
    barra de D pueda "ver" información de su propia sesión ni de una
    sesión aún en curso: la jornada usada (D-1) está siempre completamente
    cerrada antes de que D-1 mismo termine, y D-1 a su vez termina antes
    de que empiece D.
    """
    dia = df.index.normalize()
    grp = df.groupby(dia)

    high_diario = grp["high"].max()
    low_diario = grp["low"].min()
    cierre_diario = grp["close"].last()
    rango_diario = high_diario - low_diario

    umbral_rango = rango_diario.rolling(lookback_dias, min_periods=lookback_dias).quantile(rango_pct)
    media_cierre = cierre_diario.rolling(lookback_dias, min_periods=lookback_dias).mean()

    # Desplazamos un día: el valor que aparece en la fila de la jornada D
    # corresponde siempre a D-1, jornada ya completamente cerrada.
    rango_prev = rango_diario.shift(1)
    umbral_prev = umbral_rango.shift(1)
    cierre_prev = cierre_diario.shift(1)
    media_prev = media_cierre.shift(1)

    rango_prev_bar = rango_prev.reindex(dia).to_numpy()
    umbral_prev_bar = umbral_prev.reindex(dia).to_numpy()
    cierre_prev_bar = cierre_prev.reindex(dia).to_numpy()
    media_prev_bar = media_prev.reindex(dia).to_numpy()

    out = pd.DataFrame(
        {
            "rango_prev": rango_prev_bar,
            "umbral_rango_prev": umbral_prev_bar,
            "cierre_prev": cierre_prev_bar,
            "media_cierre_prev": media_prev_bar,
        },
        index=df.index,
    )
    return out


def indicators(df, lookback_dias, rango_pct, hora_cierre):
    agg = _agregados_diarios(df, lookback_dias, rango_pct)

    # Medidas continuas derivadas, útiles para auditar que no hay fuga de
    # información futura: compresión relativa del rango y distancia del
    # cierre previo respecto de su media.
    compresion_relativa = agg["rango_prev"] / agg["umbral_rango_prev"]
    distancia_cierre_media = agg["cierre_prev"] - agg["media_cierre_prev"]

    es_barra_cierre = (df.index.hour == hora_cierre).astype(int)

    out = pd.DataFrame(
        {
            "rango_prev": agg["rango_prev"],
            "umbral_rango_prev": agg["umbral_rango_prev"],
            "compresion_relativa": compresion_relativa,
            "cierre_prev": agg["cierre_prev"],
            "media_cierre_prev": agg["media_cierre_prev"],
            "distancia_cierre_media": distancia_cierre_media,
            "es_barra_cierre": es_barra_cierre,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback_dias, rango_pct, hora_cierre):
    ind = indicators(df, lookback_dias, rango_pct, hora_cierre)

    rango_contraido = ind["rango_prev"] < ind["umbral_rango_prev"]
    cierre_sobre_media = ind["cierre_prev"] > ind["media_cierre_prev"]
    condicion = rango_contraido & cierre_sobre_media

    es_barra_cierre = ind["es_barra_cierre"] == 1

    entries = (condicion & es_barra_cierre).fillna(False).astype(bool)

    # Salida en la barra inmediatamente siguiente a la entrada: mantiene la
    # exposición estrictamente durante la noche (reapertura de la sesión
    # siguiente), sin stop discrecional. Si la señal se repite, la entrada
    # vuelve a dispararse en el próximo cierre.
    exits = entries.shift(1, fill_value=False).astype(bool)

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits