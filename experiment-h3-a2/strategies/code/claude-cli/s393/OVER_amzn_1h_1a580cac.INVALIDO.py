import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "ventana_rango": (10, 150, "int"),
    "percentil_rango": (0.1, 0.9, "float"),
    "ma_tendencia": (10, 250, "int"),
}


def indicators(df, hora_entrada, ventana_rango, percentil_rango, ma_tendencia):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Cociente de rango de la barra, usando solo datos de la propia barra (ya cerrada).
    range_ratio = (high - low) / close

    # Umbral de percentil calculado SOLO con barras ya cerradas (excluye la barra actual
    # para no mirar su propio valor dentro de la ventana de referencia).
    rolling_quantile = (
        range_ratio.shift(1)
        .rolling(window=int(ventana_rango), min_periods=int(ventana_rango))
        .quantile(percentil_rango)
    )

    # Media móvil de tendencia primaria, calculada con el cierre de la barra actual
    # (ya conocido en el momento de decidir la entrada al cierre).
    ma_trend = close.rolling(window=int(ma_tendencia), min_periods=int(ma_tendencia)).mean()

    hour_of_bar = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["range_ratio"] = range_ratio
    out["rolling_quantile_threshold"] = rolling_quantile
    out["ma_trend"] = ma_trend
    out["hour_of_bar"] = hour_of_bar
    return out


def generate_signals(df, hora_entrada, ventana_rango, percentil_rango, ma_tendencia):
    ind = indicators(df, hora_entrada, ventana_rango, percentil_rango, ma_tendencia)

    close = df["close"]

    es_hora_entrada = ind["hour_of_bar"] == int(hora_entrada)
    rango_contenido = ind["range_ratio"] < ind["rolling_quantile_threshold"]
    tendencia_alcista = close > ind["ma_trend"]

    entries = es_hora_entrada & rango_contenido & tendencia_alcista
    entries = entries.fillna(False)

    # Salida incondicional en la barra inmediatamente siguiente a la entrada
    # (primera barra de la sesión siguiente, dado que el dataset solo contiene
    # barras de sesión regular).
    exits = entries.shift(1, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits