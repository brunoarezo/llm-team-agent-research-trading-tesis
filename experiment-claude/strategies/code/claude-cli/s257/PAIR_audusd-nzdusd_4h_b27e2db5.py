import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "pct_bajo": (0.02, 0.20, "float"),
    "hold_max": (10, 120, "int"),
    "confirm_barras": (2, 6, "int"),
}


def _spread(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, ventana, pct_bajo, hold_max, confirm_barras):
    s = _spread(df_a, df_b)

    q_bajo = s.rolling(ventana, min_periods=ventana).quantile(pct_bajo)
    q_alto = s.rolling(ventana, min_periods=ventana).quantile(1.0 - pct_bajo)
    q_mediana = s.rolling(ventana, min_periods=ventana).quantile(0.50)

    confirm_barras = int(confirm_barras)
    min_reciente = s.rolling(confirm_barras, min_periods=confirm_barras).min()
    max_reciente = s.rolling(confirm_barras, min_periods=confirm_barras).max()

    barato = s < q_bajo
    caro = s > q_alto
    rebote_desde_min = s > min_reciente
    retroceso_desde_max = s < max_reciente

    out = pd.DataFrame(index=s.index)
    out["spread"] = s
    out["q_bajo"] = q_bajo
    out["q_alto"] = q_alto
    out["q_mediana"] = q_mediana
    out["min_reciente"] = min_reciente
    out["max_reciente"] = max_reciente
    out["barato"] = barato
    out["caro"] = caro
    out["rebote_desde_min"] = rebote_desde_min
    out["retroceso_desde_max"] = retroceso_desde_max
    return out


def generate_signals(df_a, df_b, ventana, pct_bajo, hold_max, confirm_barras):
    ind = indicators(df_a, df_b, ventana, pct_bajo, hold_max, confirm_barras)
    s = ind["spread"]

    entradas_largo_raw = ind["barato"] & ind["rebote_desde_min"]
    entradas_corto_raw = ind["caro"] & ind["retroceso_desde_max"]

    # Exclusividad estricta por si ambas condiciones coincidieran en la misma barra
    entradas_largo_raw = entradas_largo_raw & ~entradas_corto_raw
    entradas_corto_raw = entradas_corto_raw & ~entradas_largo_raw

    n = len(s)
    entradas_largo = pd.Series(False, index=s.index)
    entradas_corto = pd.Series(False, index=s.index)
    salidas_largo = pd.Series(False, index=s.index)
    salidas_corto = pd.Series(False, index=s.index)

    hold_max = int(hold_max)
    valid = ind["q_mediana"].notna()

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    idx = s.index
    for i in range(n):
        if not valid.iloc[i]:
            continue

        if posicion == 0:
            if entradas_largo_raw.iloc[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entradas_corto_raw.iloc[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            mediana = ind["q_mediana"].iloc[i]
            valor = s.iloc[i]

            cruce_mediana = False
            if posicion == 1 and valor >= mediana:
                cruce_mediana = True
            elif posicion == -1 and valor <= mediana:
                cruce_mediana = True

            tiempo_agotado = barras_en_pos >= hold_max

            if cruce_mediana or tiempo_agotado:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto