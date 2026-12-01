import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z_entrada": (1.0, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "ventana_rango": (5, 50, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, ventana_rango):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # spread eurusd + usdcad -> exposicion euro-CAD
    spread = log_a + log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv.replace(0, np.nan)

    # filtro de calma: rango medio reciente vs mediana historica de rango
    rango_a = (df_a["high"] - df_a["low"])
    rango_b = (df_b["high"] - df_b["low"])
    rango_medio = (rango_a + rango_b) / 2.0

    rango_reciente = rango_medio.rolling(ventana_rango, min_periods=ventana_rango).mean()
    rango_mediana_hist = rango_medio.rolling(200, min_periods=200).median()

    filtro_calma = rango_reciente < rango_mediana_hist

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["rango_reciente"] = rango_reciente
    out["rango_mediana_hist"] = rango_mediana_hist
    out["filtro_calma"] = filtro_calma

    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, ventana_rango):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, ventana_rango)

    z = ind["z"]
    calma = ind["filtro_calma"].fillna(False)

    valido = z.notna()

    # entradas: spread barato -> largo spread ; spread caro -> corto spread
    entradas_largo = valido & calma & (z <= -umbral_z_entrada)
    entradas_corto = valido & calma & (z >= umbral_z_entrada)

    # nunca ambas a la vez (son mutuamente excluyentes por construccion, pero se fuerza)
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    n = len(z)
    salidas_largo = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.values
    entr_largo_vals = entradas_largo.values
    entr_corto_vals = entradas_corto.values
    sal_largo_vals = np.zeros(n, dtype=bool)
    sal_corto_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        zi_valido = not np.isnan(zi)

        if en_largo:
            barras_en_pos += 1
            condicion_reversion = zi_valido and (abs(zi) <= umbral_z_salida)
            condicion_tiempo = barras_en_pos >= hold_max
            if condicion_reversion or condicion_tiempo:
                sal_largo_vals[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            condicion_reversion = zi_valido and (abs(zi) <= umbral_z_salida)
            condicion_tiempo = barras_en_pos >= hold_max
            if condicion_reversion or condicion_tiempo:
                sal_corto_vals[i] = True
                en_corto = False
                barras_en_pos = 0

        # las entradas se evaluan solo si no se acaba de abrir/cerrar en esta misma barra
        if not en_largo and not en_corto:
            if entr_largo_vals[i]:
                en_largo = True
                barras_en_pos = 0
            elif entr_corto_vals[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(sal_largo_vals, index=z.index)
    salidas_corto = pd.Series(sal_corto_vals, index=z.index)

    # las entradas finales solo cuentan si efectivamente no hay conflicto con la logica de estado
    # (se recalculan las series brutas de entrada, ya excluyentes entre si)
    return entradas_largo, salidas_largo, entradas_corto, salidas_corto