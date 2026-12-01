import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "percentil_vol": (60.0, 95.0, "float"),
    "hold_max": (24, 240, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, percentil_vol, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    log_ratio = (log_a - log_b).reindex(close_a.index)

    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z_score = (log_ratio - media) / desv.replace(0.0, np.nan)

    ret_ratio = log_ratio.diff()
    vol_realizada = ret_ratio.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    # Percentil expansivo de la volatilidad realizada, usando solo datos hasta la barra actual
    umbral_vol = vol_realizada.expanding(min_periods=ventana).quantile(percentil_vol / 100.0)

    regimen_tranquilo = vol_realizada <= umbral_vol

    df = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "desv": desv,
            "z_score": z_score,
            "vol_realizada": vol_realizada,
            "umbral_vol": umbral_vol,
            "regimen_tranquilo": regimen_tranquilo,
        },
        index=close_a.index,
    )

    return df


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, percentil_vol, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, percentil_vol, hold_max)

    z = ind["z_score"]
    regimen_ok = ind["regimen_tranquilo"].fillna(False)

    z_valido = z.notna()

    entradas_largo_raw = z_valido & regimen_ok & (z < -umbral_entrada)
    entradas_corto_raw = z_valido & regimen_ok & (z > umbral_entrada)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    entrada_largo_vals = entradas_largo_raw.to_numpy()
    entrada_corto_vals = entradas_corto_raw.to_numpy()
    z_valido_vals = z_valido.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        z_ok = z_valido_vals[i]

        if posicion == 1:
            barras_en_pos += 1
            salir = (z_ok and zi >= -umbral_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            salir = (z_ok and zi <= umbral_salida) or (barras_en_pos >= hold_max)
            if salir:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

        if posicion == 0:
            if entrada_largo_vals[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entrada_corto_vals[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto