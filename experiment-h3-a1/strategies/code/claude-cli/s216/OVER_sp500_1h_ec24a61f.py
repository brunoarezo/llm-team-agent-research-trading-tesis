import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "umbral_compresion": (0.5, 1.2, "float"),
    "umbral_tercio": (0.55, 0.95, "float"),
    "hora_cierre": (14, 22, "int"),
    "hora_apertura": (0, 12, "int"),
}


def indicators(df, atr_n, umbral_compresion, umbral_tercio, hora_cierre, hora_apertura):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango verdadero por barra (usa solo el cierre anterior, información pasada).
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # ATR: rango verdadero medio de las últimas atr_n barras (ventana causal).
    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()

    # Referencia de "normalidad": mediana del ATR en una ventana atr_n*3,
    # también causal (rolling por defecto mira hacia atrás).
    ventana_mediana = atr_n * 3
    atr_mediana = atr.rolling(window=ventana_mediana, min_periods=ventana_mediana).median()
    atr_mediana_segura = atr_mediana.replace(0, np.nan)

    # Compresión de rango: ATR actual / mediana histórica del ATR.
    rango_ratio = atr / atr_mediana_segura

    # Rango intradía acumulado (día natural del índice), causal: cummax/cummin
    # solo usan barras ya vistas del mismo día.
    dia = df.index.normalize()
    dia_high = high.groupby(dia).cummax()
    dia_low = low.groupby(dia).cummin()
    rango_dia = (dia_high - dia_low).replace(0, np.nan)

    # Posición del cierre dentro del rango del día (0 = mínimo, 1 = máximo).
    pct_en_rango = (close - dia_low) / rango_dia

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["rango_ratio"] = rango_ratio
    out["dia_high"] = dia_high
    out["dia_low"] = dia_low
    out["pct_en_rango"] = pct_en_rango
    return out


def generate_signals(df, atr_n, umbral_compresion, umbral_tercio, hora_cierre, hora_apertura):
    ind = indicators(df, atr_n, umbral_compresion, umbral_tercio, hora_cierre, hora_apertura)

    hora = pd.Series(df.index.hour, index=df.index)

    # Barra cuyo cierre coincide con el final de la sesión de contado.
    es_barra_cierre = hora == hora_cierre

    # Compresión de rango: ATR reciente por debajo de su propia mediana.
    compresion = ind["rango_ratio"] < umbral_compresion

    # Cierre en el tercio (o zona parametrizada) superior del rango del día.
    cierre_fuerte = ind["pct_en_rango"] > umbral_tercio

    entries = (es_barra_cierre & compresion & cierre_fuerte).fillna(False)

    # Salida en la primera barra de la reapertura (hora >= hora_apertura,
    # y en datos horarios sin huecos esto coincide con hora == hora_apertura).
    exits = (hora == hora_apertura).fillna(False)

    return entries, exits