import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "hold_max": (10, 300, "int"),
    "std_pct_min": (0.05, 0.5, "float"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, std_pct_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    s = log_a + log_b

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()

    z = (s - media) / desv

    percentil_desv = desv.rolling(window=500, min_periods=ventana).quantile(std_pct_min)

    desv_activa = desv > percentil_desv

    out = pd.DataFrame(index=df_a.index)
    out["s"] = s
    out["media_s"] = media
    out["desv_s"] = desv
    out["z"] = z
    out["percentil_desv"] = percentil_desv
    out["desv_activa"] = desv_activa

    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, std_pct_min):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, std_pct_min)

    z = ind["z"]
    desv_activa = ind["desv_activa"]

    valido = z.notna() & desv_activa

    barato = valido & (z < -entry_z)
    caro = valido & (z > entry_z)

    cerca_centro = z.notna() & (z.abs() <= exit_z)

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    barato_vals = barato.values
    caro_vals = caro.values
    cerca_vals = cerca_centro.values
    valido_vals = valido.values

    for i in range(n):
        if not np.isnan(z_vals[i]) is False:
            pass

        if posicion == 0:
            if barato_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif caro_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            salir_por_reversion = bool(valido_vals[i]) and bool(cerca_vals[i]) or (
                cerca_vals[i] if valido_vals[i] else False
            )
            salir_por_tiempo = barras_en_pos >= hold_max
            if (cerca_vals[i] if not np.isnan(z_vals[i]) else False) or salir_por_tiempo:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir_por_tiempo = barras_en_pos >= hold_max
            if (cerca_vals[i] if not np.isnan(z_vals[i]) else False) or salir_por_tiempo:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto