import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "calma_n": (10, 80, "int"),
    "hold_max": (10, 200, "int"),
}


def _log_ratio(df_a, df_b):
    return np.log(df_a["close"] / df_b["close"])


def _realized_range(df_a, df_b, calma_n):
    # rango realizado conjunto: suma de rangos relativos (high-low)/close
    # de ambas series, promediado sobre calma_n barras -> proxy de
    # "cuánto se mueve" el yen en cada cruce, sin usar información futura.
    range_a = (df_a["high"] - df_a["low"]) / df_a["close"]
    range_b = (df_b["high"] - df_b["low"]) / df_b["close"]
    joint = range_a + range_b
    return joint.rolling(window=calma_n, min_periods=calma_n).mean()


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, calma_n, hold_max):
    log_ratio = _log_ratio(df_a, df_b)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    zscore = (log_ratio - media) / desviacion.replace(0.0, np.nan)

    rango_conjunto = _realized_range(df_a, df_b, calma_n)

    # percentiles históricos expansivos (solo pasado, sin mirar el futuro):
    # usamos rank percentil sobre la ventana expansiva hasta la barra actual.
    pct_calma = rango_conjunto.expanding(min_periods=calma_n).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
            "rango_conjunto": rango_conjunto,
            "pct_calma": pct_calma,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, calma_n, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, calma_n, hold_max)

    zscore = ind["zscore"]
    pct_calma = ind["pct_calma"]

    valido = zscore.notna() & pct_calma.notna()

    yen_tranquilo = pct_calma <= 0.60
    yen_shock = pct_calma >= 0.90

    entradas_largo = valido & yen_tranquilo & (zscore < -umbral_z)
    entradas_corto = valido & yen_tranquilo & (zscore > umbral_z)

    # las condiciones de entrada largo/corto son mutuamente excluyentes
    # porque zscore no puede ser simultáneamente < -umbral_z y > umbral_z
    # (umbral_z > 0 siempre por PARAM_SPACE).

    salidas_por_z = valido & (zscore.abs() < umbral_salida)
    salidas_por_shock = valido & yen_shock

    salidas_largo = salidas_por_z | salidas_por_shock
    salidas_corto = salidas_por_z | salidas_por_shock

    # hold_max: forzar salida tras un número máximo de barras en posición,
    # contando barras desde la última entrada de cada lado (sin mirar futuro).
    n = len(df_a)
    idx = df_a.index

    barras_en_largo = np.zeros(n, dtype=np.int64)
    barras_en_corto = np.zeros(n, dtype=np.int64)

    en_largo = False
    en_corto = False
    contador_largo = 0
    contador_corto = 0

    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()
    salidas_largo_arr = salidas_largo.to_numpy().copy()
    salidas_corto_arr = salidas_corto.to_numpy().copy()

    for i in range(n):
        if en_largo:
            contador_largo += 1
            if contador_largo >= hold_max:
                salidas_largo_arr[i] = True
        if en_corto:
            contador_corto += 1
            if contador_corto >= hold_max:
                salidas_corto_arr[i] = True

        if en_largo and salidas_largo_arr[i]:
            en_largo = False
            contador_largo = 0
        if en_corto and salidas_corto_arr[i]:
            en_corto = False
            contador_corto = 0

        if not en_largo and entradas_largo_arr[i] and not en_corto:
            en_largo = True
            contador_largo = 0
        if not en_corto and entradas_corto_arr[i] and not en_largo:
            en_corto = True
            contador_corto = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto