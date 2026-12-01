import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (14, 20, "int"),
    "hora_apertura": (5, 11, "int"),
    "rango_mult": (0.4, 2.0, "float"),
    "n_rango": (5, 60, "int"),
    "max_barras": (12, 48, "int"),
}


def indicators(df, hora_cierre, hora_apertura, rango_mult, n_rango, max_barras):
    """
    Valores continuos intermedios usados por la estrategia.

    - rango: high - low de cada barra.
    - hora: hora del día de cada barra (según el índice de fecha).
    - es_hora_cierre / es_hora_apertura: máscara de la hora candidata a
      cierre europeo / apertura europea siguiente.
    - mediana_rango_hora_cierre: mediana del rango de las últimas n_rango
      barras QUE CAYERON en hora_cierre (una por día hábil), calculada
      solo con información estrictamente anterior (shift(1)) para no
      incluir el rango de la barra actual.
    - ratio_rango: rango de la barra / mediana histórica de esa misma hora.
      Es la variable continua que subyace al filtro de "rango contenido".
    - punto_medio: punto medio del rango de la barra (low + 0.5*rango),
      usado para verificar si el cierre quedó en la mitad superior.
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low
    hora = pd.Series(df.index.hour, index=df.index)

    es_hora_cierre = hora == hora_cierre
    es_hora_apertura = hora == hora_apertura

    # Submuestra compacta con solo las barras de la hora de cierre (una por
    # día hábil, en orden cronológico). El rolling sobre esta submuestra sí
    # representa "las últimas n_rango barras de esa misma hora".
    idx_cierre = df.index[es_hora_cierre]
    rango_en_cierre = rango.loc[idx_cierre]
    mediana_compacta = (
        rango_en_cierre.rolling(window=n_rango, min_periods=n_rango)
        .median()
        .shift(1)
    )
    # Se reinserta en el índice completo: queda NaN en las barras que no son
    # la hora de cierre, y en las primeras ocurrencias sin historial suficiente.
    mediana_rango_hora_cierre = mediana_compacta.reindex(df.index)

    ratio_rango = rango / mediana_rango_hora_cierre
    punto_medio = low + 0.5 * rango

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["hora"] = hora
    out["es_hora_cierre"] = es_hora_cierre
    out["es_hora_apertura"] = es_hora_apertura
    out["mediana_rango_hora_cierre"] = mediana_rango_hora_cierre
    out["ratio_rango"] = ratio_rango
    out["punto_medio"] = punto_medio
    out["cierre_sobre_apertura"] = close > open_
    out["cierre_mitad_superior"] = close >= punto_medio
    return out


def generate_signals(df, hora_cierre, hora_apertura, rango_mult, n_rango, max_barras):
    """
    Entradas: en la barra de hora_cierre, si el rango de la barra es menor
    que rango_mult veces la mediana histórica del rango de esa misma hora
    (barras estrictamente anteriores) Y el cierre está por encima de su
    apertura o en la mitad superior de su propio rango.

    Salidas: en la primera barra de hora_apertura posterior a la entrada,
    o de forma forzosa tras max_barras barras si esa hora no aparece antes.

    El seguimiento entrada->salida se hace con un bucle secuencial que solo
    usa información ya materializada hasta la barra actual (sin mirar hacia
    adelante): en cada paso se decide con lo que ya se conoce en ese punto.
    """
    ind = indicators(df, hora_cierre, hora_apertura, rango_mult, n_rango, max_barras)

    condicion_rango = ind["ratio_rango"] < rango_mult
    condicion_cierre = ind["cierre_sobre_apertura"] | ind["cierre_mitad_superior"]
    señal_bruta = (
        ind["es_hora_cierre"]
        & ind["mediana_rango_hora_cierre"].notna()
        & condicion_rango
        & condicion_cierre
    ).fillna(False).to_numpy()

    es_hora_apertura = ind["es_hora_apertura"].to_numpy()

    n = len(df)
    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_operacion = 0

    for i in range(n):
        if en_posicion:
            barras_en_operacion += 1
            if es_hora_apertura[i] or barras_en_operacion >= max_barras:
                salidas[i] = True
                en_posicion = False

        if (not en_posicion) and (not salidas[i]) and señal_bruta[i]:
            entradas[i] = True
            en_posicion = True
            barras_en_operacion = 0

    entries = pd.Series(entradas, index=df.index)
    exits = pd.Series(salidas, index=df.index)
    return entries, exits