import pandas as pd
import numpy as np

# Hora (según la marca temporal propia de cada barra, en la zona horaria en
# la que vengan los datos) de la última barra de 2h de la sesión de contado
# americana, es decir, la barra que INCLUYE el cierre oficial. Es un hecho de
# calendario de la sesión (conocido de antemano), no un parámetro a optimizar
# ni un dato derivado de barras futuras: se calcula barra a barra a partir de
# su propia marca temporal.
HORA_ULTIMA_BARRA_SESION = 20

PARAM_SPACE = {
    "n_atr": (5, 40, "int"),
    "umbral_rango": (0.3, 1.5, "float"),
    "hold_max": (1, 20, "int"),
}


def indicators(df, n_atr, umbral_rango, hold_max):
    fechas_idx = df.index.normalize()
    fechas = pd.Series(fechas_idx, index=df.index)

    # Resumen por sesión diaria (usa todas las barras de ese día). Este
    # resumen de un día D solo se emplea, más abajo, a partir de la sesión
    # SIGUIENTE (D+1) mediante un shift(1) a nivel diario: nunca se usa para
    # decidir algo sobre las propias barras del día D.
    diario = df.groupby(fechas_idx).agg(
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    diario = diario.sort_index()

    cierre_anterior = diario["close"].shift(1)
    tr_dia = pd.concat(
        [
            diario["high"] - diario["low"],
            (diario["high"] - cierre_anterior).abs(),
            (diario["low"] - cierre_anterior).abs(),
        ],
        axis=1,
    ).max(axis=1)

    media_tr = tr_dia.rolling(n_atr, min_periods=n_atr).mean()
    ratio_diario = tr_dia / media_tr

    # El rango verdadero de un día y su media móvil solo se conocen tras el
    # cierre de ese día, así que solo pueden usarse a partir de la sesión
    # siguiente: shift(1) a nivel DIARIO (no sobre las filas intradía).
    ratio_disponible = ratio_diario.shift(1)
    tr_disponible = tr_dia.shift(1)
    media_disponible = media_tr.shift(1)

    ratio_rango = pd.Series(
        ratio_disponible.reindex(fechas_idx).to_numpy(), index=df.index
    )
    tr_dia_previo = pd.Series(
        tr_disponible.reindex(fechas_idx).to_numpy(), index=df.index
    )
    media_tr_previa = pd.Series(
        media_disponible.reindex(fechas_idx).to_numpy(), index=df.index
    )

    # Primera barra de cada sesión: compara la fecha de la barra actual con
    # la de la barra INMEDIATAMENTE ANTERIOR (shift(1), es decir, hacia atrás
    # en el tiempo). No requiere conocer ninguna barra futura.
    fecha_anterior = fechas.shift(1)
    es_primera_barra_sesion = (fechas != fecha_anterior).astype(int)
    es_primera_barra_sesion.iloc[0] = 1

    # Última barra de la sesión: se determina exclusivamente con la marca
    # horaria de la PROPIA barra (hecho fijo de calendario de la sesión), sin
    # mirar ninguna barra posterior.
    es_ultima_barra_sesion = pd.Series(
        (df.index.hour == HORA_ULTIMA_BARRA_SESION).astype(int), index=df.index
    )

    margen_umbral = umbral_rango - ratio_rango

    out = pd.DataFrame(index=df.index)
    out["tr_dia_previo"] = tr_dia_previo
    out["media_tr_previa"] = media_tr_previa
    out["ratio_rango"] = ratio_rango
    out["margen_umbral"] = margen_umbral
    out["es_primera_barra_sesion"] = es_primera_barra_sesion
    out["es_ultima_barra_sesion"] = es_ultima_barra_sesion
    return out


def generate_signals(df, n_atr, umbral_rango, hold_max):
    ind = indicators(df, n_atr, umbral_rango, hold_max)

    ratio_rango = ind["ratio_rango"]
    es_ultima_barra_sesion = ind["es_ultima_barra_sesion"].astype(bool)
    es_primera_barra_sesion = ind["es_primera_barra_sesion"].astype(bool)

    condicion_rango_contraido = ratio_rango < umbral_rango

    # Entrada: última barra de 2h de la sesión (cierre oficial), con el
    # rango verdadero del día previo ya cerrado (relativo a su media de
    # n_atr días) por debajo del umbral. Todo lo que interviene ya está
    # fijado antes de que empiece esta barra.
    entries = (
        es_ultima_barra_sesion & condicion_rango_contraido & ratio_rango.notna()
    )

    n = len(df)
    exits = pd.Series(False, index=df.index)
    primera_barra_np = es_primera_barra_sesion.to_numpy()
    posiciones_entrada = np.flatnonzero(entries.to_numpy())

    # Salida: cierre de la primera barra de 2h de la sesión siguiente. Se
    # localiza recorriendo hacia ADELANTE desde cada entrada ya conocida
    # (no se usa ningún precio ni indicador futuro para decidir la entrada;
    # solo se aplica la regla de salida, causal, sobre entradas ya fijadas).
    # Si no hay reapertura dentro de hold_max barras (festivo), se fuerza el
    # cierre en esa barra límite.
    for pos in posiciones_entrada:
        limite = min(pos + int(hold_max), n - 1)
        salida = None
        for j in range(pos + 1, limite + 1):
            if primera_barra_np[j]:
                salida = j
                break
        if salida is None:
            salida = limite
        exits.iloc[salida] = True

    return entries, exits