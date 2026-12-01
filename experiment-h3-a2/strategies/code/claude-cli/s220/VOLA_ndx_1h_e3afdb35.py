import pandas as pd
import numpy as np

# Horas (en la zona horaria del índice de datos) que se asumen como referencia
# de la sesión de contado americana: última barra completa de la sesión RTH
# y primera barra de la reapertura del día siguiente. Son hechos de calendario,
# no parámetros libres de la estrategia.
SESSION_CLOSE_HOUR = 16
SESSION_OPEN_HOUR = 10

PARAM_SPACE = {
    "n_barras_sesion": (3, 12, "int"),
    "ventana_rango": (5, 40, "int"),
    "umbral_compresion": (0.3, 0.95, "float"),
    "max_barras_tenencia": (4, 30, "int"),
}


def _compute_core(df, n_barras_sesion, ventana_rango, umbral_compresion, max_barras_tenencia):
    high = df["high"]
    low = df["low"]

    # Rango de la sesión (aprox. rango verdadero) usando las últimas
    # n_barras_sesion barras ya cerradas, incluida la barra actual.
    rolling_high = high.rolling(n_barras_sesion, min_periods=n_barras_sesion).max()
    rolling_low = low.rolling(n_barras_sesion, min_periods=n_barras_sesion).min()
    rango_sesion = rolling_high - rolling_low

    hours = df.index.hour
    is_session_close = pd.Series(hours == SESSION_CLOSE_HOUR, index=df.index)
    is_session_open = pd.Series(hours == SESSION_OPEN_HOUR, index=df.index)

    # Serie compacta solo con los valores de rango en las barras de cierre
    # de sesión (preserva el orden temporal de las sesiones).
    cierres_idx = df.index[is_session_close]
    rango_cierres_compacto = rango_sesion.loc[cierres_idx]

    # Mediana sobre las 'ventana_rango' sesiones PREVIAS (shift(1) excluye
    # la sesión actual, evitando comparar el rango consigo mismo).
    mediana_prev_compacta = (
        rango_cierres_compacto.shift(1)
        .rolling(ventana_rango, min_periods=ventana_rango)
        .median()
    )

    # Se reindexa al índice completo y se propaga hacia adelante (ffill,
    # solo con información pasada) para tener un valor continuo por barra.
    mediana_prev_full = mediana_prev_compacta.reindex(df.index).ffill()

    return rango_sesion, mediana_prev_full, is_session_close, is_session_open


def indicators(df, n_barras_sesion, ventana_rango, umbral_compresion, max_barras_tenencia):
    rango_sesion, mediana_prev_full, is_session_close, is_session_open = _compute_core(
        df, n_barras_sesion, ventana_rango, umbral_compresion, max_barras_tenencia
    )

    umbral_absoluto = umbral_compresion * mediana_prev_full
    ratio_compresion = rango_sesion / mediana_prev_full

    out = pd.DataFrame(index=df.index)
    out["rango_sesion"] = rango_sesion
    out["mediana_rango_previa"] = mediana_prev_full
    out["umbral_absoluto"] = umbral_absoluto
    out["ratio_compresion"] = ratio_compresion
    out["es_cierre_sesion"] = is_session_close.astype(float)
    out["es_apertura_sesion"] = is_session_open.astype(float)
    return out


def generate_signals(df, n_barras_sesion, ventana_rango, umbral_compresion, max_barras_tenencia):
    rango_sesion, mediana_prev_full, is_session_close, is_session_open = _compute_core(
        df, n_barras_sesion, ventana_rango, umbral_compresion, max_barras_tenencia
    )

    condicion_compresion = rango_sesion < (umbral_compresion * mediana_prev_full)
    entries = (
        is_session_close
        & rango_sesion.notna()
        & mediana_prev_full.notna()
        & condicion_compresion
    )
    entries = entries.fillna(False).astype(bool)

    exits = pd.Series(False, index=df.index)

    n = len(df)
    entry_positions = np.flatnonzero(entries.values)
    open_flags = is_session_open.values

    for pos in entry_positions:
        limite = min(pos + max_barras_tenencia, n - 1)
        if limite <= pos:
            continue
        salida = None
        # Primera barra de reapertura de contado estrictamente posterior
        # a la entrada, dentro del máximo de barras de tenencia.
        for j in range(pos + 1, limite + 1):
            if open_flags[j]:
                salida = j
                break
        if salida is None:
            salida = limite
        exits.iloc[salida] = True

    return entries, exits