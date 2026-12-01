import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_dias": (5, 40, "int"),
    "umbral_rango": (0.2, 1.2, "float"),
    "hold_max": (2, 24, "int"),
    "hora_apertura": (6, 11, "int"),
    "hora_cierre": (13, 18, "int"),
}

# Timeframe fijo de la estrategia (barras de 2h), no es un parámetro libre:
# se usa solo para saber, a partir del horario propio de cada barra, si esa
# barra ya alcanza el corte de hora_cierre (sin mirar ninguna fila futura).
_TAM_BARRA_HORAS = 2.0


def _series_sesion(df, hora_apertura, hora_cierre):
    hour = df.index.hour.to_numpy(dtype=float)

    en_sesion = pd.Series((hour >= hora_apertura) & (hour < hora_cierre), index=df.index)

    # Barra que, por su propio horario de inicio y la duración fija de la
    # vela, ya alcanza o cruza hora_cierre: es la última barra de la sesión
    # diurna. No depende de ninguna fila posterior del DataFrame.
    es_ultima_sesion = en_sesion & pd.Series((hour + _TAM_BARRA_HORAS) >= hora_cierre, index=df.index)

    # Primera barra de la sesión: está en sesión y la barra INMEDIATAMENTE
    # ANTERIOR (pasado) no lo estaba.
    prev_en_sesion = en_sesion.shift(1, fill_value=False)
    es_primera_sesion = en_sesion & (~prev_en_sesion)

    # Rango y punto medio acumulados (expanding, causal) desde el inicio de
    # la sesión diurna de cada día hasta la barra actual.
    rango_parcial = pd.Series(np.nan, index=df.index)
    mid_parcial = pd.Series(np.nan, index=df.index)

    if en_sesion.any():
        sub = df.loc[en_sesion, ["high", "low"]].copy()
        sub["fecha"] = sub.index.normalize()
        grp = sub.groupby("fecha")
        run_max = grp["high"].cummax()
        run_min = grp["low"].cummin()
        rango_parcial.loc[sub.index] = (run_max - run_min).to_numpy()
        mid_parcial.loc[sub.index] = ((run_max + run_min) / 2.0).to_numpy()

    return en_sesion, es_ultima_sesion, es_primera_sesion, rango_parcial, mid_parcial


def _mediana_previa(rango_parcial, es_ultima_sesion, n_dias):
    rango_sesion = rango_parcial.where(es_ultima_sesion)
    compacto = rango_sesion.dropna()
    mediana_compacta = compacto.shift(1).rolling(n_dias, min_periods=n_dias).median()
    mediana = pd.Series(np.nan, index=rango_parcial.index)
    mediana.loc[mediana_compacta.index] = mediana_compacta.to_numpy()
    return mediana, rango_sesion


def indicators(df, n_dias, umbral_rango, hold_max, hora_apertura, hora_cierre):
    (en_sesion, es_ultima_sesion, es_primera_sesion,
     rango_parcial, mid_parcial) = _series_sesion(df, hora_apertura, hora_cierre)

    mediana_previa, rango_sesion = _mediana_previa(rango_parcial, es_ultima_sesion, n_dias)
    umbral = mediana_previa * umbral_rango

    out = pd.DataFrame(index=df.index)
    out["en_sesion_diurna"] = en_sesion.astype(float)
    out["rango_parcial_sesion"] = rango_parcial.ffill()
    out["mid_parcial_sesion"] = mid_parcial.ffill()
    out["rango_sesion_cerrada"] = rango_sesion.ffill()
    out["mediana_rango_previo"] = mediana_previa.ffill()
    out["umbral_contraccion"] = umbral.ffill()
    out["es_ultima_barra_sesion"] = es_ultima_sesion.astype(float)
    out["es_primera_barra_sesion"] = es_primera_sesion.astype(float)
    return out


def generate_signals(df, n_dias, umbral_rango, hold_max, hora_apertura, hora_cierre):
    (en_sesion, es_ultima_sesion, es_primera_sesion,
     rango_parcial, mid_parcial) = _series_sesion(df, hora_apertura, hora_cierre)

    mediana_previa, _ = _mediana_previa(rango_parcial, es_ultima_sesion, n_dias)

    rango_contraido = rango_parcial <= (mediana_previa * umbral_rango)
    sin_liquidacion = df["close"] > mid_parcial

    entrada_candidata = (
        es_ultima_sesion
        & mediana_previa.notna()
        & rango_contraido
        & sin_liquidacion
    )

    n = len(df)
    entrada_arr = entrada_candidata.to_numpy()
    salida_natural_arr = es_primera_sesion.to_numpy()

    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0
    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            if salida_natural_arr[i] or barras_en_posicion >= hold_max:
                salidas[i] = True
                en_posicion = False
                barras_en_posicion = 0
        if (not en_posicion) and entrada_arr[i]:
            entradas[i] = True
            en_posicion = True
            barras_en_posicion = 0

    entries = pd.Series(entradas, index=df.index)
    exits = pd.Series(salidas, index=df.index)
    return entries, exits