import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "m": (1.0, 4.0, "float"),
    "f": (0.2, 2.0, "float"),
    "hold_bars": (3, 48, "int"),
}


def indicators(df_a, df_b, ventana, m, f, hold_bars):
    close_ag = df_a["close"]
    close_au = df_b["close"]

    r_ag = close_ag / close_ag.shift(1) - 1
    r_au = close_au / close_au.shift(1) - 1

    std_ag = r_ag.rolling(ventana).std()
    std_au = r_au.rolling(ventana).std()

    umbral_ag = -m * std_ag
    umbral_au = f * std_au

    condicion_plata_extrema = r_ag < umbral_ag
    condicion_oro_normal = r_au.abs() < umbral_au

    out = pd.DataFrame(index=df_a.index)
    out["r_ag"] = r_ag
    out["r_au"] = r_au
    out["std_ag"] = std_ag
    out["std_au"] = std_au
    out["umbral_ag"] = umbral_ag
    out["umbral_au"] = umbral_au
    out["condicion_plata_extrema"] = condicion_plata_extrema
    out["condicion_oro_normal"] = condicion_oro_normal
    out["senal_entrada"] = condicion_plata_extrema & condicion_oro_normal

    return out


def generate_signals(df_a, df_b, ventana, m, f, hold_bars):
    ind = indicators(df_a, df_b, ventana, m, f, hold_bars)
    close_ag = df_a["close"]
    n = len(df_a)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    senal = ind["senal_entrada"].fillna(False).to_numpy()
    precios = close_ag.to_numpy()

    en_posicion = False
    idx_entrada = -1
    precio_entrada = np.nan
    barras_en_posicion = 0

    idx_entrar_out = []
    idx_salir_out = []

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            r_acumulado = precios[i] / precio_entrada - 1
            if r_acumulado > 0 or barras_en_posicion >= hold_bars:
                idx_salir_out.append(i)
                en_posicion = False
                idx_entrada = -1
                precio_entrada = np.nan
                barras_en_posicion = 0
            continue

        # No estamos en posicion: revisar si la barra anterior disparo la senal
        # (la entrada se ejecuta en la apertura de la barra siguiente al cierre
        # que confirma la condicion, por eso miramos senal[i-1])
        if i > 0 and senal[i - 1]:
            idx_entrar_out.append(i)
            en_posicion = True
            precio_entrada = precios[i]
            barras_en_posicion = 0

    if idx_entrar_out:
        entradas_largo.iloc[idx_entrar_out] = True
    if idx_salir_out:
        salidas_largo.iloc[idx_salir_out] = True

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto