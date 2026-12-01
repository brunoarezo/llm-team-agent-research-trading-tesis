import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tendencia_n": (20, 150, "int"),
    "retroceso_min": (0.2, 1.0, "float"),
    "retroceso_max": (1.0, 2.5, "float"),
    "vol_n": (5, 40, "int"),
    "hold_max": (5, 40, "int"),
}


def _spread(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def _true_range_spread(df_a, df_b, spread):
    # Rango verdadero del spread sintético, usando high/low/close de cada pata
    log_high = np.log(df_a["high"]) - np.log(df_b["low"])
    log_low = np.log(df_a["low"]) - np.log(df_b["high"])
    prev_close = spread.shift(1)
    tr = pd.concat([
        (log_high - log_low).abs(),
        (log_high - prev_close).abs(),
        (log_low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df_a, df_b, tendencia_n, retroceso_min, retroceso_max, vol_n, hold_max):
    spread = _spread(df_a, df_b)

    media_tendencia = spread.rolling(tendencia_n).mean()

    # Máximo de las últimas tendencia_n barras, SIN incluir información futura:
    # rolling().max() con ventana hacia atrás usa solo datos hasta la barra actual.
    max_tendencia = spread.rolling(tendencia_n).max()

    desviacion = spread.rolling(tendencia_n).std()

    # Retroceso en desviaciones típicas por debajo del máximo reciente
    retroceso_std = (max_tendencia - spread) / desviacion.replace(0, np.nan)

    # Rango verdadero medio del spread
    tr = _true_range_spread(df_a, df_b, spread)
    atr_spread = tr.rolling(vol_n).mean()

    # Percentil 60 de la propia distribución de ATR de las últimas 100 barras
    # (rolling quantile, causal: solo usa el pasado hasta la barra actual)
    atr_p60 = atr_spread.rolling(100).quantile(0.60)

    tendencia_alcista = spread > media_tendencia
    regimen_comprimido = atr_spread < atr_p60

    df = pd.DataFrame({
        "spread": spread,
        "media_tendencia": media_tendencia,
        "max_tendencia": max_tendencia,
        "desviacion": desviacion,
        "retroceso_std": retroceso_std,
        "atr_spread": atr_spread,
        "atr_p60": atr_p60,
        "tendencia_alcista": tendencia_alcista,
        "regimen_comprimido": regimen_comprimido,
    }, index=df_a.index)

    return df


def generate_signals(df_a, df_b, tendencia_n, retroceso_min, retroceso_max, vol_n, hold_max):
    ind = indicators(df_a, df_b, tendencia_n, retroceso_min, retroceso_max, vol_n, hold_max)

    spread = ind["spread"]
    media_tendencia = ind["media_tendencia"]
    max_tendencia = ind["max_tendencia"]
    retroceso_std = ind["retroceso_std"]
    tendencia_alcista = ind["tendencia_alcista"]
    regimen_comprimido = ind["regimen_comprimido"]

    validos = (
        media_tendencia.notna()
        & max_tendencia.notna()
        & retroceso_std.notna()
        & ind["atr_p60"].notna()
    )

    entradas_largo = (
        tendencia_alcista
        & (retroceso_std >= retroceso_min)
        & (retroceso_std <= retroceso_max)
        & regimen_comprimido
        & validos
    ).fillna(False)

    # El par es simétrico: solo operamos la pata "barata" (largo del spread).
    # No existe condición espejo coherente para "corto" dentro de esta idea de carry
    # (el carry se cobra solo en la dirección alcista del spread), por lo que
    # las entradas en corto quedan deshabilitadas de forma explícita y exclusiva.
    entradas_corto = pd.Series(False, index=spread.index)

    n = len(spread)
    salidas_largo = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    spread_vals = spread.values
    media_vals = media_tendencia.values
    max_vals = max_tendencia.values
    entradas_largo_vals = entradas_largo.values

    en_posicion = False
    barras_en_posicion = 0
    max_al_entrar = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            caro = (not np.isnan(max_al_entrar)) and (spread_vals[i] >= max_al_entrar)
            ruptura = (not np.isnan(media_vals[i])) and (spread_vals[i] < media_vals[i])
            tiempo_agotado = barras_en_posicion >= hold_max

            if caro or ruptura or tiempo_agotado:
                salidas_largo[i] = True
                en_posicion = False
                barras_en_posicion = 0
                max_al_entrar = np.nan
            continue

        if entradas_largo_vals[i]:
            en_posicion = True
            barras_en_posicion = 0
            max_al_entrar = max_vals[i]

    salidas_largo = pd.Series(salidas_largo, index=spread.index)
    salidas_corto = pd.Series(salidas_corto, index=spread.index)

    # Garantizar exclusividad estricta entre entrada largo y entrada corto
    entradas_corto = entradas_corto & ~entradas_largo

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto