import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (100, 900, "int"),
    "k_entrada": (0.5, 3.0, "float"),
    "k_stop": (2.0, 6.0, "float"),
    "hold_bars": (15, 150, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    """Log-spread y estadísticos robustos (mediana, IQR) sobre ventana larga,
    calculados con barras estrictamente anteriores a la actual (shift(1))."""
    log_spread = np.log(df_a["close"]) - np.log(df_b["close"])

    roll = log_spread.rolling(window=ventana, min_periods=ventana)
    mediana = roll.median().shift(1)
    q25 = roll.quantile(0.25).shift(1)
    q75 = roll.quantile(0.75).shift(1)
    iqr = q75 - q25

    return log_spread, mediana, iqr


def indicators(df_a, df_b, ventana, k_entrada, k_stop, hold_bars):
    log_spread, mediana, iqr = _spread_stats(df_a, df_b, ventana)

    banda_entrada_inf = mediana - k_entrada * iqr
    banda_entrada_sup = mediana + k_entrada * iqr
    banda_stop_inf = mediana - k_stop * iqr
    banda_stop_sup = mediana + k_stop * iqr

    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "mediana": mediana,
            "iqr": iqr,
            "banda_entrada_inf": banda_entrada_inf,
            "banda_entrada_sup": banda_entrada_sup,
            "banda_stop_inf": banda_stop_inf,
            "banda_stop_sup": banda_stop_sup,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, k_entrada, k_stop, hold_bars):
    ind = indicators(df_a, df_b, ventana, k_entrada, k_stop, hold_bars)

    log_spread = ind["log_spread"].to_numpy()
    mediana = ind["mediana"].to_numpy()
    banda_entrada_inf = ind["banda_entrada_inf"].to_numpy()
    banda_entrada_sup = ind["banda_entrada_sup"].to_numpy()
    banda_stop_inf = ind["banda_stop_inf"].to_numpy()
    banda_stop_sup = ind["banda_stop_sup"].to_numpy()

    n = len(log_spread)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_abiertas = 0

    for t in range(n):
        valido = (
            not np.isnan(log_spread[t])
            and not np.isnan(mediana[t])
            and not np.isnan(banda_entrada_inf[t])
            and not np.isnan(banda_stop_inf[t])
        )
        if not valido:
            continue

        if posicion == 0:
            if log_spread[t] < banda_entrada_inf[t]:
                entradas_largo[t] = True
                posicion = 1
                barras_abiertas = 0
            elif log_spread[t] > banda_entrada_sup[t]:
                entradas_corto[t] = True
                posicion = -1
                barras_abiertas = 0

        elif posicion == 1:
            barras_abiertas += 1
            cruce_mediana = log_spread[t] >= mediana[t]
            stop_tocado = log_spread[t] < banda_stop_inf[t]
            tiempo_agotado = barras_abiertas >= hold_bars
            if cruce_mediana or stop_tocado or tiempo_agotado:
                salidas_largo[t] = True
                posicion = 0
                barras_abiertas = 0

        elif posicion == -1:
            barras_abiertas += 1
            cruce_mediana = log_spread[t] <= mediana[t]
            stop_tocado = log_spread[t] > banda_stop_sup[t]
            tiempo_agotado = barras_abiertas >= hold_bars
            if cruce_mediana or stop_tocado or tiempo_agotado:
                salidas_corto[t] = True
                posicion = 0
                barras_abiertas = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )