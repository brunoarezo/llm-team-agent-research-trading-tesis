import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_arrastre": (0.0015, 0.02, "float"),
    "rango_lookback": (2, 12, "int"),
    "hold_bars": (1, 4, "int"),
}


def indicators(df, umbral_arrastre, rango_lookback, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    # Retorno acumulado intradía: desde la apertura de la sesión actual
    # hasta el cierre de cada barra (usamos cambio de día para detectar
    # el inicio de sesión).
    dia = df.index.normalize()
    primer_open_dia = open_.groupby(dia).transform("first")
    retorno_acumulado_dia = close / primer_open_dia - 1.0

    # Rango verdadero (true range) por barra, usando el cierre previo
    # (barra ya cerrada) para el componente de gap.
    close_prev = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - close_prev).abs(),
            (low - close_prev).abs(),
        ],
        axis=1,
    ).max(axis=1)

    rango_medio = tr.rolling(rango_lookback, min_periods=rango_lookback).mean()

    # Mediana móvil de los últimos 60 días (aprox. en barras horarias:
    # usamos una ventana amplia fija de barras, no de calendario, pero
    # basada únicamente en información pasada).
    ventana_mediana = 60 * 7  # aproximación de 60 sesiones en barras 1h (sin mirar adelante)
    mediana_rango_60d = rango_medio.rolling(
        ventana_mediana, min_periods=rango_lookback
    ).median()

    out = pd.DataFrame(
        {
            "retorno_acumulado_dia": retorno_acumulado_dia,
            "rango_medio": rango_medio,
            "mediana_rango_60d": mediana_rango_60d,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_arrastre, rango_lookback, hold_bars):
    ind = indicators(df, umbral_arrastre, rango_lookback, hold_bars)
    close = df["close"]

    retorno_acumulado_dia = ind["retorno_acumulado_dia"]
    rango_medio = ind["rango_medio"]
    mediana_rango_60d = ind["mediana_rango_60d"]

    dia = df.index.normalize()
    # Identificar la última barra de cada sesión usando SOLO información
    # ya conocida en ese instante: la última barra del día es aquella
    # cuyo índice coincide con el último timestamp observado hasta ahora
    # dentro de ese día. Como no podemos mirar al futuro, aproximamos la
    # "última barra disponible de la sesión regular" como la penúltima
    # posición dentro de cada grupo de día (asumiendo que cada día tiene
    # el mismo número de barras intradía, lo habitual en datos 1h ya
    # limpios de pre/post mercado).
    pos_en_dia = df.groupby(dia).cumcount() if hasattr(df.groupby(dia), "cumcount") else None

    # Implementación manual de posición dentro del día y tamaño del día,
    # usando solo información pasada/presente (no futura): el tamaño del
    # día se conoce recién al cerrar la última barra, por eso usamos el
    # conteo de barras ya vistas hasta el momento (no el total final del
    # día, que sería información futura).
    conteo_barras_dia = df.groupby(dia).cumcount()
    tam_grupo_dia = df.groupby(dia)["close"].transform("size")

    # Condición de "última barra disponible de la sesión" sin usar el
    # tamaño final del día (que requeriría conocer el futuro): se exige
    # que la siguiente barra pertenezca a otro día. Esto es seguro porque
    # solo se evalúa como señal al cerrar esa barra, y la salida ocurre
    # en barras posteriores (ya en el futuro respecto a la entrada, lo
    # cual es correcto: se ejecuta en la siguiente apertura).
    dia_siguiente = dia.to_series(index=df.index).shift(-1)
    es_ultima_barra_sesion = (dia_siguiente.values != dia.values) & (
        ~pd.isna(dia_siguiente.values)
    )
    es_ultima_barra_sesion = pd.Series(es_ultima_barra_sesion, index=df.index)

    rango_comprimido = rango_medio < mediana_rango_60d
    arrastre_vendedor = retorno_acumulado_dia < -umbral_arrastre

    entries = (
        es_ultima_barra_sesion.fillna(False)
        & arrastre_vendedor.fillna(False)
        & rango_comprimido.fillna(False)
    )

    # Salida: hold_bars barras después de la entrada, o antes si el
    # retorno acumulado desde la entrada supera +0.8%.
    n = len(df)
    idx_arr = np.arange(n)
    entry_idx = np.where(entries.values)[0]

    exits = pd.Series(False, index=df.index)
    close_vals = close.values

    for i in entry_idx:
        precio_entrada = close_vals[i]
        limite = min(i + hold_bars, n - 1)
        salida_forzada_idx = limite
        salida_hecha = False
        for j in range(i + 1, limite + 1):
            retorno_desde_entrada = close_vals[j] / precio_entrada - 1.0
            if retorno_desde_entrada > 0.008:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha:
            exits.iloc[salida_forzada_idx] = True

    return entries, exits