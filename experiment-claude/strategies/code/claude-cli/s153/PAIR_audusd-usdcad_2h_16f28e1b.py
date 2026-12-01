import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 100, "int"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    # df_a = audusd, df_b = usdcad
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = (log_a + log_b).reindex(df_a.index)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv.replace(0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max)
    z = ind["zscore"]
    z_prev = z.shift(1)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    # cruce fresco hacia zonas extremas
    cruce_bajo = (z < -entry_z) & ~(z_prev < -entry_z)
    cruce_alto = (z > entry_z) & ~(z_prev > entry_z)

    valid = z.notna() & z_prev.notna()
    cruce_bajo = cruce_bajo & valid
    cruce_alto = cruce_alto & valid

    z_vals = z.values
    cruce_bajo_vals = cruce_bajo.values
    cruce_alto_vals = cruce_alto.values

    entradas_largo_vals = np.zeros(n, dtype=bool)
    salidas_largo_vals = np.zeros(n, dtype=bool)
    entradas_corto_vals = np.zeros(n, dtype=bool)
    salidas_corto_vals = np.zeros(n, dtype=bool)

    posicion = 0  # 0 plano, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if posicion == 0:
            if cruce_bajo_vals[i]:
                entradas_largo_vals[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cruce_alto_vals[i]:
                entradas_corto_vals[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_tiempo = barras_en_pos >= hold_max
            salir_por_z = False
            if not np.isnan(zi):
                if posicion == 1 and zi >= -exit_z:
                    salir_por_z = True
                elif posicion == -1 and zi <= exit_z:
                    salir_por_z = True

            if salir_por_z or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo_vals[i] = True
                else:
                    salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=idx)
    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto = pd.Series(entradas_corto_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto