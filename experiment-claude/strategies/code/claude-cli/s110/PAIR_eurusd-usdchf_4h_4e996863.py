import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_z": (20, 200, "int"),
    "entrada_z": (1.0, 3.0, "float"),
    "salida_z": (0.1, 1.5, "float"),
    "vol_min_mult": (0.3, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana_z, entrada_z, salida_z, vol_min_mult, hold_max):
    # df_a = eurusd, df_b = usdchf
    # r = log(eurusd) + log(usdchf) = log(eurchf), aisla el ancla euro-franco
    r = np.log(df_a["close"]) + np.log(df_b["close"])

    media_r = r.rolling(ventana_z, min_periods=ventana_z).mean()
    desv_r = r.rolling(ventana_z, min_periods=ventana_z).std()
    z = (r - media_r) / desv_r

    # filtro de volatilidad minima relativa: desv actual vs media movil larga
    # de esa misma desv, usando solo datos pasados (rolling, sin centrar)
    desv_media_larga = desv_r.rolling(250, min_periods=250).mean()
    vol_ok = desv_r >= (vol_min_mult * desv_media_larga)

    out = pd.DataFrame(
        {
            "r": r,
            "media_r": media_r,
            "desv_r": desv_r,
            "z": z,
            "desv_media_larga": desv_media_larga,
            "vol_ok": vol_ok.astype(float),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana_z, entrada_z, salida_z, vol_min_mult, hold_max):
    ind = indicators(df_a, df_b, ventana_z, entrada_z, salida_z, vol_min_mult, hold_max)

    idx = df_a.index
    n = len(idx)

    z = ind["z"].to_numpy()
    vol_ok = ind["vol_ok"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # maquina de estados secuencial: necesaria para el stop temporal (hold_max),
    # que depende de cuantas barras lleva abierta la posicion, no solo del
    # valor actual del indicador. Solo usa z[i] y vol_ok[i] de la barra actual.
    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue

        if state == 0:
            ok = bool(vol_ok[i]) if not np.isnan(vol_ok[i]) else False
            if ok and zi < -entrada_z:
                entradas_largo[i] = True
                state = 1
                bars_in_pos = 0
            elif ok and zi > entrada_z:
                entradas_corto[i] = True
                state = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            salir = (abs(zi) <= salida_z) or (bars_in_pos >= hold_max)
            if salir:
                if state == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                state = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto