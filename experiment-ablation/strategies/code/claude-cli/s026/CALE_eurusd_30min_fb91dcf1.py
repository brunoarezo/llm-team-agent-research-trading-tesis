import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (5, 30, "int"),            # ventana ATR (barras de 30min)
    "m": (1.0, 3.0, "float"),       # multiplicador ATR para detectar caida anomala
    "m_stop": (0.5, 3.0, "float"),  # multiplicador ATR adicional para el stop
    "hora_entrada": (3, 10, "int"), # hora UTC de corte para medir el impulso del lunes
    "hora_salida": (12, 20, "int"), # hora UTC de salida por tiempo
}


def _semana_key(df):
    """Agrupa cada barra en su 'semana de trading' (domingo..viernes juntos)."""
    idx = df.index
    desplazado = idx + pd.Timedelta(days=1)
    iso = desplazado.isocalendar()
    clave = iso["year"].astype("int64") * 100 + iso["week"].astype("int64")
    return pd.Series(clave.values, index=idx, name="week_key")


def _calcular(df, n, m, m_stop, hora_entrada, hora_salida):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    week_key = _semana_key(df)

    # ATR clasico, solo usa la barra actual y pasadas
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n, min_periods=n).mean()

    # Apertura de la semana (primera barra, valor conocido desde ese instante en adelante)
    open_semana = open_.groupby(week_key).transform("first")

    # Cierre inmediatamente anterior al inicio de semana (cierre del viernes previo)
    es_inicio_semana = week_key.ne(week_key.shift(1))
    if len(es_inicio_semana) > 0:
        es_inicio_semana.iloc[0] = True
    marca_prev_close = close.shift(1).where(es_inicio_semana)
    prev_close_semana = marca_prev_close.groupby(week_key).transform(lambda s: s.ffill())

    # Movimiento acumulado desde el inicio de la semana hasta la barra actual (continuo)
    movimiento_semana = close - open_semana

    es_lunes = df.index.dayofweek == 0
    en_hora_entrada = (df.index.hour == hora_entrada) & (df.index.minute == 0)
    en_hora_salida = (df.index.hour == hora_salida) & (df.index.minute == 0)

    entradas_crudo = (
        es_lunes
        & en_hora_entrada
        & (movimiento_semana < 0)
        & (movimiento_semana.abs() > (m * atr))
    )
    entradas = entradas_crudo.fillna(False)

    # Precio y ATR en el momento de la entrada, propagados hacia adelante dentro de la misma semana
    marca_precio_entrada = close.where(entradas)
    precio_entrada = marca_precio_entrada.groupby(week_key).transform(lambda s: s.ffill())

    marca_atr_entrada = atr.where(entradas)
    atr_entrada = marca_atr_entrada.groupby(week_key).transform(lambda s: s.ffill())

    salida_objetivo = close >= prev_close_semana
    salida_stop = close <= (precio_entrada - m_stop * atr_entrada)

    salidas_crudo = (
        es_lunes
        & precio_entrada.notna()
        & (~entradas)
        & (salida_objetivo | salida_stop | en_hora_salida)
    )
    salidas = salidas_crudo.fillna(False)

    indic = pd.DataFrame(
        {
            "atr": atr,
            "open_semana": open_semana,
            "prev_close_semana": prev_close_semana,
            "movimiento_semana": movimiento_semana,
            "precio_entrada": precio_entrada,
            "atr_entrada": atr_entrada,
        },
        index=df.index,
    )

    return indic, entradas.astype(bool), salidas.astype(bool)


def indicators(df, n, m, m_stop, hora_entrada, hora_salida):
    indic, _, _ = _calcular(df, n, m, m_stop, hora_entrada, hora_salida)
    return indic


def generate_signals(df, n, m, m_stop, hora_entrada, hora_salida):
    _, entradas, salidas = _calcular(df, n, m, m_stop, hora_entrada, hora_salida)
    return entradas, salidas