import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_mom": (3, 30, "int"),           # barras cerradas para el retorno acumulado (momentum)
    "n_tendencia": (10, 60, "int"),    # periodo de la SMA de tendencia
    "entrada_hora_idx": (0, 5, "int"), # posición (0..5) entre las barras 4h del día para la entrada del lunes
    "salida_hora_idx": (0, 5, "int"),  # posición (0..5) entre las barras 4h del día para la salida del jueves
}


def _horas_disponibles(df):
    # Detecta, a partir de los datos reales, qué horas del día están presentes
    # en las barras (p.ej. 0,4,8,12,16,20 para timeframe 4h). Esto evita que un
    # parámetro de "hora" arbitrario no coincida nunca con una marca de tiempo
    # real del dataset (causa típica de que la señal no dispare jamás).
    horas = sorted(pd.unique(df.index.hour))
    if len(horas) == 0:
        horas = [0]
    return horas


def indicators(df, n_mom, n_tendencia, entrada_hora_idx, salida_hora_idx):
    close = df["close"]

    # Retorno acumulado sobre las últimas n_mom barras ya cerradas (sin mirar al futuro).
    momentum = close.pct_change(n_mom)

    # SMA de tendencia, solo con información pasada/actual.
    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    horas = _horas_disponibles(df)
    entrada_hora = horas[entrada_hora_idx % len(horas)]
    salida_hora = horas[salida_hora_idx % len(horas)]

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["momentum"] = momentum
    out["sma_tendencia"] = sma_tendencia
    out["dow"] = df.index.dayofweek.astype(float)          # 0 = lunes, 3 = jueves
    out["hora"] = df.index.hour.astype(float)
    out["entrada_hora"] = float(entrada_hora)
    out["salida_hora"] = float(salida_hora)
    return out


def generate_signals(df, n_mom, n_tendencia, entrada_hora_idx, salida_hora_idx):
    ind = indicators(df, n_mom, n_tendencia, entrada_hora_idx, salida_hora_idx)

    dow = df.index.dayofweek
    hora = df.index.hour

    horas = _horas_disponibles(df)
    entrada_hora = horas[entrada_hora_idx % len(horas)]
    salida_hora = horas[salida_hora_idx % len(horas)]

    es_lunes_entrada = (dow == 0) & (hora == entrada_hora)
    es_jueves_salida = (dow == 3) & (hora == salida_hora)

    momentum_positivo = ind["momentum"] > 0
    sobre_tendencia = ind["close"] > ind["sma_tendencia"]

    entries = es_lunes_entrada & momentum_positivo & sobre_tendencia
    exits = pd.Series(es_jueves_salida, index=df.index)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits