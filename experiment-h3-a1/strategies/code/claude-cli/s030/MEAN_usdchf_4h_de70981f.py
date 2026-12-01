import pandas as pd
import numpy as np

# Estrategia: reversión a la media en usdchf tras apreciación extrema del franco
# (retorno acumulado de usdchf muy negativo = franco muy fuerte, comprado en
# exceso por flujo de repatriación/refugio forzado). Se entra en usdchf cuando
# ese retorno cae por debajo de un percentil bajo histórico y el precio ya
# muestra el primer signo de estabilización (cierre por encima del mínimo de
# las últimas 3 barras cerradas). Se sale al recuperar la mediana de cierres
# reciente o tras un número máximo de barras en posición.

PARAM_SPACE = {
    "n_ret": (5, 30, "int"),          # ventana del retorno acumulado y de la mediana de salida
    "pct_bajo": (2.0, 25.0, "float"), # percentil bajo (en %) que define "sobreventa profunda"
    "ventana_pct": (100, 750, "int"), # ventana histórica sobre la que se calcula ese percentil
    "hold_max": (5, 60, "int"),       # barras máximas en posición antes de salir por tiempo
}


def indicators(df, n_ret, pct_bajo, ventana_pct, hold_max):
    close = df["close"]

    # Retorno acumulado sobre las últimas n_ret barras (barras cerradas: solo pasado)
    ret_acum = close / close.shift(n_ret) - 1.0

    # Umbral de sobreventa: percentil móvil (histórico, no de toda la serie)
    min_p = max(20, ventana_pct // 5)
    umbral_bajo = ret_acum.rolling(ventana_pct, min_periods=min_p).quantile(pct_bajo / 100.0)

    # Primer signo de estabilización: mínimo de las últimas 3 barras cerradas
    min_3 = close.rolling(3).min()

    # Mediana de cierres de las últimas n_ret barras, usada como objetivo de salida
    mediana_n = close.rolling(n_ret).median()

    out = pd.DataFrame(
        {
            "ret_acum": ret_acum,
            "umbral_bajo": umbral_bajo,
            "min_3": min_3,
            "mediana_n": mediana_n,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ret, pct_bajo, ventana_pct, hold_max):
    ind = indicators(df, n_ret, pct_bajo, ventana_pct, hold_max)
    close = df["close"]

    sobreventa = ind["ret_acum"] < ind["umbral_bajo"]
    estabilizacion = close > ind["min_3"]
    entradas_crudas = (sobreventa & estabilizacion).fillna(False)

    mediana_n = ind["mediana_n"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0

    for i in range(n):
        if not en_posicion:
            if bool(entradas_crudas.iloc[i]):
                entries.iloc[i] = True
                en_posicion = True
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            med_i = mediana_n.iloc[i]
            cierre_por_mediana = bool(close.iloc[i] > med_i) if pd.notna(med_i) else False
            cierre_por_tiempo = barras_en_pos >= hold_max

            if cierre_por_mediana or cierre_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False

    return entries, exits