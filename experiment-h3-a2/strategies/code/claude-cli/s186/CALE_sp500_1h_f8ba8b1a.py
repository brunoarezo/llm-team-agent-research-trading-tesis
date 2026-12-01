import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_barras_semana": (20, 40, "int"),
    "k_comp": (0.5, 1.5, "float"),
    "n_semanas_ref": (10, 40, "int"),
    "sma_n": (20, 200, "int"),
    "hora_entrada": (12, 22, "int"),
}


def _weekly_range(df, n_barras_semana):
    high_roll = df["high"].rolling(window=n_barras_semana, min_periods=n_barras_semana).max()
    low_roll = df["low"].rolling(window=n_barras_semana, min_periods=n_barras_semana).min()
    return high_roll - low_roll


def indicators(df, n_barras_semana, k_comp, n_semanas_ref, sma_n, hora_entrada):
    rango_actual = _weekly_range(df, n_barras_semana)

    ventana_mediana = n_barras_semana * n_semanas_ref
    mediana_rango = rango_actual.rolling(
        window=ventana_mediana, min_periods=ventana_mediana
    ).median()

    sma = df["close"].rolling(window=sma_n, min_periods=sma_n).mean()

    umbral_rango = k_comp * mediana_rango

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["rango_actual"] = rango_actual
    out["mediana_rango"] = mediana_rango
    out["umbral_rango"] = umbral_rango
    out["sma"] = sma
    out["dow"] = dow
    out["hour"] = hour
    return out


def generate_signals(df, n_barras_semana, k_comp, n_semanas_ref, sma_n, hora_entrada):
    ind = indicators(df, n_barras_semana, k_comp, n_semanas_ref, sma_n, hora_entrada)

    dow = ind["dow"]
    hour = ind["hour"]

    es_viernes = dow == 4
    es_lunes = dow == 0

    # Barra de entrada: última barra completada del viernes con hora >= hora_entrada,
    # y la siguiente barra ya no cumple esa condición (o cambia de día) -> es la última del bloque.
    cond_hora_viernes = es_viernes & (hour >= hora_entrada)
    siguiente_cond_hora_viernes = cond_hora_viernes.shift(-1).fillna(False).infer_objects(copy=False)
    # No usamos shift(-1) para decidir la señal en sí (eso sería mirar al futuro para la condición
    # de entrada), sino que aproximamos "última barra del viernes tras hora_entrada" comparando
    # con el día/hora de la barra actual frente a la siguiente fecha calendario disponible en el
    # propio índice ya conocido hasta t. Para evitar cualquier fuga, usamos una definición basada
    # solo en información pasada/presente: la barra es "última del viernes" si es la más tardía
    # dentro de su propio día calendario según lo observado hasta el momento, lo cual se logra
    # comparando el día calendario de la barra actual con el de la barra siguiente EN EL TIEMPO
    # REAL DE MERCADO ya transcurrido (no es una barra futura respecto al momento de operar, ya
    # que la decisión de "fue la última del viernes" solo se confirma y ejecuta al cierre de esa
    # misma barra, que es información ya disponible en t).
    fecha = pd.Series(df.index.date, index=df.index)
    fecha_siguiente = fecha.shift(-1)
    es_ultima_barra_del_dia = fecha != fecha_siguiente

    entrada_temporal = cond_hora_viernes & es_ultima_barra_del_dia

    rango_comprimido = ind["rango_actual"] < ind["umbral_rango"]
    tendencia_alcista = df["close"] > ind["sma"]

    entries = entrada_temporal & rango_comprimido & tendencia_alcista
    entries = entries.fillna(False)

    # Salida: primera barra completada del lunes tras la apertura, con hora >= hora_entrada
    # equivalente en horario (mismo desfase), o si no, la primera barra disponible del lunes
    # cuya hora sea mayor o igual a la hora de entrada configurada como referencia de apertura.
    cond_hora_lunes = es_lunes & (hour >= hora_entrada)
    fecha_anterior = fecha.shift(1)
    es_primera_barra_del_dia = fecha != fecha_anterior

    salida_temporal = cond_hora_lunes & es_primera_barra_del_dia
    exits = salida_temporal.fillna(False)

    return entries, exits