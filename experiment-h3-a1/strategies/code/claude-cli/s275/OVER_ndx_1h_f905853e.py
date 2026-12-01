import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 60, "int"),
    "contraction_threshold": (0.5, 1.5, "float"),
}


def _trading_day_id(df):
    """
    Identifica el inicio de cada jornada comparando la fecha de la barra
    actual únicamente con la de la barra ANTERIOR (shift(1), hacia atrás).
    Nunca se compara con la barra siguiente, así que "empieza jornada nueva"
    es conocible en el instante mismo en que ocurre, sin mirar al futuro.
    """
    dates = pd.Series(df.index.normalize(), index=df.index)
    new_day = dates.ne(dates.shift(1))
    if len(new_day) > 0:
        new_day.iloc[0] = True
    day_id = new_day.cumsum()
    return new_day, day_id


def indicators(df, vol_n, contraction_threshold):
    # Nota sobre causalidad: "última barra de la jornada" no puede
    # determinarse en la propia barra sin mirar la fecha de la barra
    # siguiente (eso es exactamente el shift(-1) prohibido). La forma
    # causal de operacionalizar "jornada ya cerrada" es: en el instante en
    # que se detecta el INICIO de una jornada nueva (comparación solo con
    # la barra anterior, permitida), la jornada previa completa ya es un
    # hecho consumado y su volumen total es conocible sin ambigüedad.
    # Por eso el condicionante se evalúa y se opera en los arranques de
    # jornada (new_day), nunca dentro de una jornada en curso.
    new_day, day_id = _trading_day_id(df)
    volume = df["volume"]

    # Volumen de tics total de cada jornada. Esta suma, tomada como serie
    # por día, todavía no se ha asignado a ninguna barra individual.
    daily_total = volume.groupby(day_id).sum()

    # Se desplaza un día completo (a nivel diario, no de barra): el valor
    # que queda disponible para la jornada D es el total ya cerrado de la
    # jornada D-1. Nunca se usa el total de la propia jornada D dentro de
    # sus propias barras.
    daily_total_closed = daily_total.shift(1)

    # Mediana móvil calculada exclusivamente sobre jornadas previas ya
    # cerradas (por construcción de daily_total_closed).
    daily_median_closed = daily_total_closed.rolling(
        vol_n, min_periods=vol_n
    ).median()

    # Se propaga el valor diario (ya cerrado) a cada barra de la jornada
    # correspondiente mediante un mapeo por día, no mediante un transform
    # que mezclaría barras futuras del mismo día.
    prev_day_volume = day_id.map(daily_total_closed)
    prev_day_median_volume = day_id.map(daily_median_closed)

    contraction_ratio = prev_day_volume / prev_day_median_volume

    out = pd.DataFrame(index=df.index)
    out["new_day_flag"] = new_day.astype(float)
    out["prev_day_volume"] = prev_day_volume
    out["prev_day_median_volume"] = prev_day_median_volume
    out["contraction_ratio"] = contraction_ratio
    return out


def generate_signals(df, vol_n, contraction_threshold):
    ind = indicators(df, vol_n, contraction_threshold)

    new_day = ind["new_day_flag"] > 0.5
    contraction_ratio = ind["contraction_ratio"]

    is_contracted = contraction_ratio < contraction_threshold

    # Entrada: en el primer bar de cada jornada (arranque detectado sin
    # mirar al futuro), si la jornada previa YA CERRADA tuvo actividad de
    # tics contraída frente a su mediana móvil de vol_n jornadas.
    entries = (new_day & is_contracted).fillna(False)

    # Salida: en el arranque de la jornada siguiente a la que originó la
    # entrada, es decir, en cada inicio de jornada posterior (cierra
    # cualquier posición abierta; si no hay posición abierta, la señal es
    # un no-op para el motor de backtest). Mantiene la posición estrictamente
    # entre dos arranques de jornada consecutivos, sin solaparse con ninguna
    # otra.
    exits = new_day.fillna(False)

    return entries, exits