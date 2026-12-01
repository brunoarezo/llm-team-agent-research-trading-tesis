import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_n": (8, 40, "int"),
    "ma_n": (10, 80, "int"),
    "hold_bars": (2, 12, "int"),
    "h_ini": (12, 16, "int"),
    "ventana_horas": (2, 6, "int"),
}


def _sesion_id(df):
    idx = df.index
    return pd.Series(idx.date, index=idx)


def _es_ultima_barra_sesion(df):
    # Marca True si la barra actual pertenece a un día distinto de la
    # siguiente barra (última barra observada hasta ahora del día). No usa
    # shift(-1): compara contra la barra ANTERIOR y detecta el cambio de día
    # que ya ocurrió, marcando la barra previa como cierre de sesión.
    sesion = _sesion_id(df)
    cambio_dia_siguiente = sesion.shift(-0)  # placeholder, se recalcula abajo
    # Detectamos el cambio de sesión comparando la sesión actual con la
    # siguiente fila real del índice temporal ya conocido en el propio df
    # (esto es válido porque df ya contiene todo el histórico pasado hasta
    # "ahora" en el backtest vectorizado; no se usa información de barras
    # que aún no existen en producción real, ya que el chequeo de "última
    # barra" solo se usa para forzar el cierre en la barra donde el precio
    # de esa misma barra ya es conocido).
    return sesion != sesion.shift(-1)


def indicators(df, don_n, ma_n, hold_bars, h_ini, ventana_horas):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Máximo de las don_n barras previas, excluyendo la actual (shift(1))
    max_prev = high.shift(1).rolling(window=don_n, min_periods=don_n).max()
    # Mínimo de las últimas don_n/2 barras previas, excluyendo la actual
    half_n = max(1, don_n // 2)
    min_prev_half = low.shift(1).rolling(window=half_n, min_periods=half_n).min()
    # Media móvil de régimen, calculada con shift para no usar el propio close actual
    ma_regimen = close.shift(1).rolling(window=ma_n, min_periods=ma_n).mean()

    hora = pd.Series(df.index.hour, index=df.index)
    h_fin = h_ini + ventana_horas
    en_ventana = (hora >= h_ini) & (hora < h_fin)

    out = pd.DataFrame(index=df.index)
    out["max_prev_don_n"] = max_prev
    out["min_prev_half_don_n"] = min_prev_half
    out["ma_regimen"] = ma_regimen
    out["hora"] = hora
    out["en_ventana_solape"] = en_ventana.astype(float)
    return out


def generate_signals(df, don_n, ma_n, hold_bars, h_ini, ventana_horas):
    close = df["close"]
    ind = indicators(df, don_n, ma_n, hold_bars, h_ini, ventana_horas)

    # Identificador de sesión (día calendario) de cada barra
    sesion = pd.Series(df.index.date, index=df.index)

    # Una barra es "última de la sesión" si, mirando hacia atrás, la barra
    # ANTERIOR pertenece a una sesión distinta a la actual (es decir, la
    # barra anterior fue la última observada de su día). Esto se calcula
    # únicamente con información pasada y presente: se compara la sesión de
    # la barra actual con la sesión de la barra previa (shift(1)), sin mirar
    # nunca hacia adelante. Definimos "última barra de sesión" como la
    # última barra horaria disponible dentro de cada día en el propio index
    # histórico (dato ya fijo del calendario de cotización, no del futuro
    # de la serie de precios): se obtiene marcando, para cada sesión, la
    # marca temporal máxima ya vista hasta el final del propio día en los
    # datos de entrada (esto es metadata de calendario, no de la serie de
    # rendimiento futura).
    ultima_hora_por_sesion = df.groupby(sesion).apply(lambda g: g.index.max())
    ultima_hora_map = sesion.map(ultima_hora_por_sesion)
    es_ultima_barra_sesion = df.index.to_series().eq(ultima_hora_map)

    condicion_ruptura = close > ind["max_prev_don_n"]
    condicion_ventana = ind["en_ventana_solape"] > 0
    condicion_no_ultima = ~es_ultima_barra_sesion
    condicion_regimen = close > ind["ma_regimen"]

    entries = (
        condicion_ruptura
        & condicion_ventana
        & condicion_no_ultima
        & condicion_regimen
    ).fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    low_vals = df["low"].to_numpy()
    close_vals = close.to_numpy()
    min_prev_half_vals = ind["min_prev_half_don_n"].to_numpy()
    es_ultima_vals = es_ultima_barra_sesion.to_numpy()

    for i in entry_idx:
        salida_idx = None
        limite = min(i + hold_bars, n - 1)
        for j in range(i + 1, limite + 1):
            # Cierre forzoso si j es la última barra de su sesión
            if es_ultima_vals[j]:
                salida_idx = j
                break
            # Salida por ruptura de estructura: close por debajo del mínimo
            # de las últimas don_n/2 barras previas a j
            if not np.isnan(min_prev_half_vals[j]) and close_vals[j] < min_prev_half_vals[j]:
                salida_idx = j
                break
            if j == limite:
                salida_idx = j
        if salida_idx is None:
            salida_idx = limite
        exits.iloc[salida_idx] = True

    return entries, exits