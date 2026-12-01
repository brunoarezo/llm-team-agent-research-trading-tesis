import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 4.0, "float"),
    "z_salida": (0.0, 1.5, "float"),
    "factor_expansion": (1.2, 4.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _calcular_z(df_a, df_b, ventana):
    # Convención: df_a = eurusd, df_b = gbpusd (según orden de Instrumentos).
    # spread = log(gbpusd) - log(eurusd) => residuo tras cancelar el dólar.
    idx = df_a.index.intersection(df_b.index)
    le = np.log(df_a.loc[idx, "close"])
    lg = np.log(df_b.loc[idx, "close"])
    spread = lg - le
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv
    desv_media_larga = desv.rolling(4 * ventana, min_periods=4 * ventana).mean()
    return idx, le, lg, spread, media, desv, z, desv_media_larga


def indicators(df_a, df_b, ventana, z_entrada, z_salida, factor_expansion, hold_max):
    idx, le, lg, spread, media, desv, z, desv_media_larga = _calcular_z(df_a, df_b, ventana)
    ratio_expansion = desv / desv_media_larga
    regimen_expandido = ratio_expansion > factor_expansion

    out = pd.DataFrame(index=idx)
    out["log_eurusd"] = le
    out["log_gbpusd"] = lg
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["desv_media_larga"] = desv_media_larga
    out["ratio_expansion"] = ratio_expansion
    out["regimen_expandido"] = regimen_expandido
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, factor_expansion, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, factor_expansion, hold_max)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = ind["z"].to_numpy()
    expandido_vals = ind["regimen_expandido"].to_numpy()
    valido_vals = ind["z"].notna().to_numpy() & ind["regimen_expandido"].notna().to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread (largo gbpusd/corto eurusd), -1 = corto spread
    barras_en_posicion = 0

    for i in range(len(idx)):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]
        no_expandido = not expandido_vals[i]

        if posicion == 0:
            if no_expandido and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif no_expandido and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            convergio = abs(zi) < z_salida
            agotado = barras_en_posicion >= hold_max

            if posicion == 1 and (convergio or agotado):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (convergio or agotado):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto