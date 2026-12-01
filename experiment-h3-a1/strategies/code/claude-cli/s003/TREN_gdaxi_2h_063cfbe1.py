import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ventana": (20, 120, "int"),      # ventana para fracción de barras alcistas y para el filtro de momentum
    "umbral_entrada": (0.50, 0.70, "float"),  # umbral superior de la fracción para entrar en largo
    "delta_histeresis": (0.05, 0.20, "float"),  # distancia bajo el umbral de entrada que define el umbral de salida
    "k_salida": (8, 50, "int"),         # ventana de barras para el stop por ruptura de mínimos
}


def _fraccion_alcista(df, n_ventana):
    """Fracción de las últimas n_ventana barras con close > open (estadístico de signo)."""
    barra_alcista = (df["close"] > df["open"]).astype(float)
    return barra_alcista.rolling(n_ventana, min_periods=n_ventana).mean()


def indicators(df, n_ventana, umbral_entrada, delta_histeresis, k_salida):
    fraccion = _fraccion_alcista(df, n_ventana)

    umbral_salida = umbral_entrada - delta_histeresis

    # Filtro de momentum: close actual vs close de n_ventana barras atrás (solo pasado)
    momentum = df["close"] - df["close"].shift(n_ventana)

    # Canal de mínimos recientes, excluyendo la barra actual (sin lookahead)
    min_reciente = df["low"].rolling(k_salida, min_periods=k_salida).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["fraccion_alcista"] = fraccion
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["momentum"] = momentum
    out["min_reciente_k"] = min_reciente
    return out


def generate_signals(df, n_ventana, umbral_entrada, delta_histeresis, k_salida):
    ind = indicators(df, n_ventana, umbral_entrada, delta_histeresis, k_salida)

    fraccion = ind["fraccion_alcista"]
    umbral_salida = ind["umbral_salida"]
    momentum = ind["momentum"]
    min_reciente = ind["min_reciente_k"]

    fraccion_prev = fraccion.shift(1)

    # Entrada: la fracción cruza al alza el umbral de entrada y hay momentum positivo
    cruce_alcista = (fraccion >= umbral_entrada) & (fraccion_prev < umbral_entrada)
    confirmacion_momentum = momentum > 0
    entries = cruce_alcista & confirmacion_momentum

    # Salida A: la fracción cruza a la baja el umbral de salida (histéresis)
    cruce_bajista = (fraccion <= umbral_salida) & (fraccion_prev > umbral_salida)

    # Salida B: ruptura del canal de mínimos recientes de k_salida barras
    ruptura_minimos = df["close"] < min_reciente

    exits = cruce_bajista | ruptura_minimos

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits