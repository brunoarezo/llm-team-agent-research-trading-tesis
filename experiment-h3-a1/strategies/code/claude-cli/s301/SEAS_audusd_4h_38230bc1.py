import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "n_tendencia": (10, 100, "int"),
    "hold_bars": (1, 20, "int"),
}


def _hora_valida_from_param(hora_entrada):
    # Los datos son barras de 4h, por lo que las horas disponibles son
    # {0, 4, 8, 12, 16, 20}. Se mapea el parámetro libre (0-23) a uno de
    # esos 6 cubos mediante módulo, de forma que CUALQUIER valor del rango
    # declarado en PARAM_SPACE siempre corresponda a una hora real de barra
    # (si no se hiciera esto, la mayoría de los valores de hora_entrada
    # jamás coincidirían con df.index.hour y la señal no dispararía nunca).
    return (int(hora_entrada) % 6) * 4


def indicators(df, hora_entrada, n_tendencia, hold_bars):
    close = df["close"]

    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    distancia_tendencia = close - sma_tendencia

    hora_valida = _hora_valida_from_param(hora_entrada)
    dia_semana = df.index.dayofweek  # lunes=0 ... domingo=6
    hora_barra = df.index.hour

    dia_valido = pd.Series(np.isin(dia_semana, [1, 2, 3]), index=df.index)
    hora_coincide = pd.Series(hora_barra == hora_valida, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["distancia_tendencia"] = distancia_tendencia
    out["dia_valido"] = dia_valido.astype(float)
    out["hora_coincide"] = hora_coincide.astype(float)
    out["hora_valida_usada"] = float(hora_valida)

    return out


def generate_signals(df, hora_entrada, n_tendencia, hold_bars):
    ind = indicators(df, hora_entrada, n_tendencia, hold_bars)

    close = df["close"]
    sma_tendencia = ind["sma_tendencia"]

    dia_valido = ind["dia_valido"] > 0.5
    hora_coincide = ind["hora_coincide"] > 0.5
    tendencia_ok = close > sma_tendencia

    entries = dia_valido & hora_coincide & tendencia_ok
    entries = entries.fillna(False)

    # Salida por tiempo: hold_bars barras después de cada entrada.
    # shift(hold_bars) solo usa entradas pasadas, nunca información futura.
    salida_por_tiempo = entries.shift(hold_bars, fill_value=False)

    # Salida por invalidación del régimen de carry: el cierre cae por
    # debajo de la media móvil de tendencia (calculada solo con datos
    # cerrados hasta la barra actual).
    salida_por_tendencia = (close < sma_tendencia).fillna(False)

    exits = salida_por_tiempo | salida_por_tendencia
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits