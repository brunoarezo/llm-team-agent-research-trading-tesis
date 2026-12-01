import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
    "max_barras": (5, 60, "int"),
}

# Barras aproximadas en un año de datos de 2h (FX cotiza ~24h, 7 días/semana en la práctica del feed)
_YEAR_BARS = 4380


def _alinear(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return df_a.loc[idx], df_b.loc[idx]


def _barras_consecutivas(bool_series):
    """Cuenta cuántas barras seguidas (incluyendo la actual) lleva bool_series en True.
    Es causal: solo usa cumsum/cumcount hasta la barra actual, nada futuro."""
    grupos = (~bool_series).cumsum()
    cuenta = bool_series.groupby(grupos).cumcount() + 1
    return cuenta.where(bool_series, 0)


def _calcular_nucleo(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    df_a, df_b = _alinear(df_a, df_b)

    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    # Retorno logarítmico de cada pata, expresado en la misma dirección de dólar:
    # usdcad sube => CAD se deprecia (pata "corta CAD"); audusd invertido para que
    # "AUD se deprecia" tenga el mismo signo que "CAD se deprecia".
    r_a = log_a.diff()
    r_b = -log_b.diff()

    # Spread como diferencial acumulado de repreciación entre las dos patas (causal: cumsum
    # solo usa datos hasta la barra actual).
    spread = (r_a - r_b).cumsum()

    spread_mean = spread.rolling(ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - spread_mean) / spread_std

    # Filtro de inercia: la desviación típica de N barras debe superar el percentil 20
    # de su propio último año (ventana móvil causal, sin usar el futuro).
    min_periodos_pct = max(ventana, 50)
    std_pct20 = spread_std.rolling(_YEAR_BARS, min_periods=min_periodos_pct).quantile(0.2)
    filtro_activo = spread_std > std_pct20

    out = pd.DataFrame(index=spread.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["std_pct20"] = std_pct20
    out["filtro_activo"] = filtro_activo.fillna(False)
    return out


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    return _calcular_nucleo(
        df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras
    )


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras):
    ind = _calcular_nucleo(
        df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, max_barras
    )
    z = ind["z"]
    filtro_activo = ind["filtro_activo"]

    z_prev = z.shift(1)

    # --- Entradas: spread barato/caro por debajo/encima de z_entrada, solo si hay
    # suficiente volatilidad reciente en el spread (filtro de inercia).
    raw_entradas_largo = (z < -umbral_entrada) & filtro_activo
    raw_entradas_corto = (z > umbral_entrada) & filtro_activo

    # --- Salida por convergencia: el z-score cruza el nivel (-umbral_salida / +umbral_salida)
    # desde el lado correspondiente. Con umbral_salida=0 equivale al cruce exacto por cero;
    # valores mayores permiten cerrar algo antes de la convergencia total.
    salida_largo_media = (z_prev < -umbral_salida) & (z >= -umbral_salida)
    salida_corto_media = (z_prev > umbral_salida) & (z <= umbral_salida)

    # --- Salida por stop: el spread se ha extendido más allá de z_stop (ruptura estructural).
    salida_largo_stop = z <= -umbral_stop
    salida_corto_stop = z >= umbral_stop

    # --- Salida por tiempo: lleva max_barras barras consecutivas alejado de la media sin converger.
    lejos_abajo = z < -umbral_salida
    lejos_arriba = z > umbral_salida
    consec_abajo = _barras_consecutivas(lejos_abajo)
    consec_arriba = _barras_consecutivas(lejos_arriba)
    salida_largo_tiempo = lejos_abajo & (consec_abajo >= max_barras)
    salida_corto_tiempo = lejos_arriba & (consec_arriba >= max_barras)

    raw_salidas_largo = salida_largo_media | salida_largo_stop | salida_largo_tiempo
    raw_salidas_corto = salida_corto_media | salida_corto_stop | salida_corto_tiempo

    # --- Exclusividad estricta entre las cuatro series: prioridad entradas > salidas,
    # y dentro de cada grupo, largo > corto.
    entradas_largo = raw_entradas_largo.fillna(False)
    entradas_corto = (raw_entradas_corto & ~entradas_largo).fillna(False)
    salidas_largo = (raw_salidas_largo & ~entradas_largo & ~entradas_corto).fillna(False)
    salidas_corto = (
        raw_salidas_corto & ~entradas_largo & ~entradas_corto & ~salidas_largo
    ).fillna(False)

    return (
        entradas_largo.astype(bool),
        salidas_largo.astype(bool),
        entradas_corto.astype(bool),
        salidas_corto.astype(bool),
    )