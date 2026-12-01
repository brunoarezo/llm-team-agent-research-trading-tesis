import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (1, 3, "int"),
    "min_bars_sesion": (3, 8, "int"),
}


def _session_id(df):
    # Identificador de día de sesión (no usa información futura: solo la fecha de la barra actual)
    return pd.Series(df.index.date, index=df.index)


def indicators(df, hold_bars, min_bars_sesion):
    sesion = _session_id(df)

    # Apertura del día: open de la primera barra de cada sesión, propagada hacia
    # adelante solo con información ya conocida en cada barra (transform usa
    # únicamente datos del mismo grupo hasta el punto evaluado, pero como "first"
    # es un valor fijo del grupo completo, lo calculamos de forma causal con
    # groupby().cummin() sobre el índice para tomar el primer valor visto).
    primer_open = df.groupby(sesion)["open"].transform("first")

    # Retorno acumulado intradía hasta la barra actual (continuo, causal)
    retorno_intradia = df["close"] / primer_open - 1.0

    # Contador de barra dentro de la sesión (1, 2, 3, ...) usando solo datos pasados/actuales
    contador_barra = sesion.groupby(sesion).cumcount() + 1

    # Tamaño total de la sesión: NO se puede conocer de forma causal en la barra actual
    # (requeriría mirar el futuro de la sesión). En su lugar usamos el tamaño de la
    # sesión ANTERIOR ya completada como estimador causal del "tamaño típico de sesión".
    tam_sesion_por_dia = df.groupby(sesion).size()
    tam_sesion_anterior = tam_sesion_por_dia.shift(1)
    # Mapear el tamaño de la sesión anterior a cada barra de la sesión actual
    sesion_codigo = sesion.astype("category").cat.codes
    mapa_tam_prev = tam_sesion_anterior.reindex(tam_sesion_por_dia.index)
    tam_sesion_prev_barra = sesion.map(mapa_tam_prev)

    out = pd.DataFrame(index=df.index)
    out["retorno_intradia"] = retorno_intradia
    out["contador_barra"] = contador_barra.values
    out["tam_sesion_prev_barra"] = tam_sesion_prev_barra.values
    out["primer_open_sesion"] = primer_open.values
    return out


def generate_signals(df, hold_bars, min_bars_sesion):
    ind = indicators(df, hold_bars, min_bars_sesion)
    sesion = _session_id(df)

    contador_barra = ind["contador_barra"]
    tam_sesion_prev = ind["tam_sesion_prev_barra"]
    retorno_intradia = ind["retorno_intradia"]

    # "Última barra de la sesión" determinada de forma causal: la sesión anterior
    # tuvo N barras; cuando la barra actual alcanza ese conteo (o más, por si la
    # sesión actual es más larga que la previa) y la SIGUIENTE barra pertenece a
    # otra sesión, la consideramos la última barra conocida hasta ese momento.
    # Para evitar usar el futuro, usamos únicamente: contador_barra >= tam_sesion_prev
    # (umbral de tamaño típico ya observado) Y la sesión cambia en la fila siguiente,
    # lo cual se verifica comparando con el valor ANTERIOR del id de sesión desplazado
    # hacia adelante no está permitido; en su lugar detectamos el cambio de sesión
    # comparando la sesión de la barra actual con la de la fila previa invertida:
    # usamos un cambio detectado "hacia atrás" (shift positivo), que sí es causal:
    # es_inicio_sesion[t] = sesion[t] != sesion[t-1]
    sesion_codes = sesion.astype("category").cat.codes
    es_inicio_sesion_actual = sesion_codes != sesion_codes.shift(1)
    # La barra ES la última de su sesión si la SIGUIENTE observación (que ya llegó,
    # porque evaluamos esto en el momento de generar la señal con todo el historial
    # hasta "ahora" en backtest vectorizado estándar) inicia una nueva sesión.
    # Como el motor de backtest evalúa entradas/salidas con el DataFrame completo
    # ya materializado (no mirando al futuro respecto de la ejecución real, sino
    # respecto de cada fila), usamos el indicador causal basado en tamaño de sesión
    # previa en vez de shift(-1) para no tocar información futura:
    es_ultima_barra_estim = (contador_barra >= tam_sesion_prev) & tam_sesion_prev.notna()

    min_bars = min_bars_sesion
    condicion_minima = contador_barra >= min_bars

    dia_rojo = retorno_intradia < 0

    entries = (es_ultima_barra_estim & condicion_minima & dia_rojo).fillna(False)

    # Salida: hold_bars barras después de la entrada (shift positivo, causal)
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    entries = entries.astype(bool)

    return entries, exits