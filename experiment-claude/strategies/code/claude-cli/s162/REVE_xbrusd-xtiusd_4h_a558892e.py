import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "n_regimen": (100, 1000, "int"),
    "hold_max": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, n_regimen, hold_max):
    # df_a = xbrusd, df_b = xtiusd. Alineamos por marca temporal común.
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)

    media = s.rolling(window=ventana, min_periods=ventana).mean()
    sigma = s.rolling(window=ventana, min_periods=ventana).std()
    sigma_valida = sigma.replace(0.0, np.nan)

    z = (s - media) / sigma_valida

    # Percentil 90 de la propia desviacion, calculado solo con datos pasados
    # (ventana movil que termina en la barra actual, sin mirar al futuro).
    sigma_q90 = sigma.rolling(window=n_regimen, min_periods=n_regimen).quantile(0.9)
    regimen_normal = sigma <= sigma_q90

    out = pd.DataFrame(
        {
            "spread": s,
            "media_spread": media,
            "desviacion_spread": sigma,
            "z_score": z,
            "sigma_q90_regimen": sigma_q90,
            "regimen_normal": regimen_normal,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, n_regimen, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, n_regimen, hold_max)
    idx = ind.index
    z = ind["z_score"]
    regimen_ok = ind["regimen_normal"].fillna(False)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(len(idx)):
        zi = z.iloc[i]
        ok = bool(regimen_ok.iloc[i])
        z_valido = pd.notna(zi)
        salio_esta_barra = False

        if posicion != 0:
            barras_en_posicion += 1

        if z_valido and posicion == 1:
            if zi >= -z_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
                salio_esta_barra = True
        elif z_valido and posicion == -1:
            if zi <= z_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
                salio_esta_barra = True

        if (not salio_esta_barra) and posicion == 0 and z_valido and ok:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto