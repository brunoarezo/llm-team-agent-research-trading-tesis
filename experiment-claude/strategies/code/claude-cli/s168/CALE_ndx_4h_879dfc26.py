import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

PARAM_SPACE = {
    "gap_dias": (1, 5, "int"),          # horizonte en días naturales para detectar un festivo US próximo
    "barras_antes_cierre": (1, 4, "int"),  # nº de barra 4h contando hacia atrás desde el cierre de sesión
    "ret_n": (2, 10, "int"),            # barras previas cerradas usadas para el filtro de retorno
    "hold_max": (2, 12, "int"),         # tope de barras en posición si no llega la reapertura
}


def _dias_hasta_festivo_us(dia_norm):
    """
    Distancia en días naturales desde cada fecha (normalizada, sin hora) hasta el
    próximo festivo federal de EE. UU. (>= esa fecha).

    Los festivos se derivan de reglas de calendario fijas (p. ej. "cuarto jueves de
    noviembre"), no de los propios precios ni de huecos observados en los datos:
    son conocidos de antemano para cualquier fecha, pasada o futura, sin necesidad
    de observar ninguna barra. Por eso usarlos no constituye look-ahead sobre la
    serie de precios: es exactamente el tipo de información de calendario que
    cualquier operador real conoce con meses de antelación.
    """
    cal = USFederalHolidayCalendar()
    inicio = pd.Timestamp(dia_norm.min())
    fin = pd.Timestamp(dia_norm.max()) + pd.Timedelta(days=400)
    festivos = cal.holidays(start=inicio, end=fin)
    festivos_sorted = np.sort(festivos.values.astype("datetime64[D]"))

    dias_vals = dia_norm.values.astype("datetime64[D]")
    pos = np.searchsorted(festivos_sorted, dias_vals, side="left")
    sin_festivo = pos >= len(festivos_sorted)
    pos_clip = np.clip(pos, 0, len(festivos_sorted) - 1)
    proxima = festivos_sorted[pos_clip]
    distancia = (proxima - dias_vals).astype("timedelta64[D]").astype(float)
    distancia[sin_festivo] = 9999.0
    return distancia


def indicators(df, gap_dias, barras_antes_cierre, ret_n, hold_max):
    idx = df.index
    dia = pd.Series(idx.normalize(), index=idx)

    # --- Día de la semana (viernes = última sesión de la semana) ---
    es_viernes = (dia.dt.dayofweek == 4).astype(float)

    # --- Distancia en días naturales al próximo festivo US (regla de calendario) ---
    dias_hasta_festivo = pd.Series(_dias_hasta_festivo_us(dia), index=idx)

    # --- Posición dentro de la sesión, contando SOLO barras ya vistas (causal) ---
    pos_desde_inicio = df.groupby(dia).cumcount().astype(float)
    pos_desde_inicio.index = idx

    # --- Nº de barras esperado hoy = nº de barras REALES de la sesión anterior ---
    # (nunca el tamaño del propio día en curso, que incluiría barras futuras)
    conteo_por_dia = df.groupby(dia).size()
    conteo_por_dia_prev = conteo_por_dia.shift(1)  # sesión anterior, ya cerrada
    barras_totales_estimadas = dia.map(conteo_por_dia_prev)
    barras_totales_estimadas = barras_totales_estimadas.fillna(np.inf)

    barras_restantes_estimadas = barras_totales_estimadas - 1.0 - pos_desde_inicio

    # --- Retorno de las ret_n barras previas, todas ya cerradas (excluye la barra actual) ---
    close_prev = df["close"].shift(1)
    retorno_previo = close_prev / close_prev.shift(ret_n) - 1.0

    out = pd.DataFrame(
        {
            "es_viernes": es_viernes,
            "dias_hasta_festivo": dias_hasta_festivo,
            "pos_desde_inicio_dia": pos_desde_inicio,
            "barras_totales_estimadas": barras_totales_estimadas,
            "barras_restantes_estimadas": barras_restantes_estimadas,
            "retorno_previo": retorno_previo,
        },
        index=idx,
    )
    return out


def generate_signals(df, gap_dias, barras_antes_cierre, ret_n, hold_max):
    ind = indicators(df, gap_dias, barras_antes_cierre, ret_n, hold_max)
    idx = df.index
    n = len(df)

    # Día "disparador": viernes, o festivo US a <= gap_dias días naturales vista.
    es_dia_disparo = (ind["es_viernes"] == 1.0) | (
        (ind["dias_hasta_festivo"] >= 1.0) & (ind["dias_hasta_festivo"] <= float(gap_dias))
    )

    # Barra objetivo: la nº `barras_antes_cierre` contando hacia atrás desde el
    # cierre de la sesión, estimado con el tamaño de la sesión ANTERIOR (causal).
    restantes = ind["barras_restantes_estimadas"]
    es_barra_objetivo = np.isfinite(restantes.values) & (
        restantes.values == float(barras_antes_cierre - 1)
    )

    # Filtro de confirmación: retorno de las ret_n barras previas ya cerradas <= 0.
    filtro_confirmacion = ind["retorno_previo"].notna() & (ind["retorno_previo"] <= 0.0)

    condicion_entrada = (
        es_dia_disparo.values & es_barra_objetivo & filtro_confirmacion.values
    )

    # Primera barra de cada sesión (detectada al llegar, comparando solo con la
    # barra ANTERIOR ya conocida: causal, sin mirar hacia delante).
    dia = pd.Series(idx.normalize(), index=idx)
    es_primera_barra_dia = (dia != dia.shift(1)).fillna(True).values

    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_transcurridas = 0

    for i in range(n):
        if en_posicion:
            barras_transcurridas += 1
            if es_primera_barra_dia[i] or barras_transcurridas >= hold_max:
                salidas[i] = True
                en_posicion = False
                barras_transcurridas = 0

        if (not en_posicion) and condicion_entrada[i]:
            entradas[i] = True
            en_posicion = True
            barras_transcurridas = 0

    entries = pd.Series(entradas, index=idx)
    exits = pd.Series(salidas, index=idx)
    return entries, exits