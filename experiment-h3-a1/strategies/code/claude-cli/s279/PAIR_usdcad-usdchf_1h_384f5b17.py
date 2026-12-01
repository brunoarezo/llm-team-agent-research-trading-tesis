import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "vol_bars": (1, 10, "int"),
    "hold_max": (20, 300, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_bars, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a / close_b)
    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desv = desv.replace(0.0, np.nan)

    z = (r - media) / desv

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, vol_bars, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, vol_bars, hold_max)
    z = ind["z"]
    n = len(z)

    idx = z.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    # Condicion de "cruce reciente": |z| supero el umbral en alguna de las
    # ultimas vol_bars barras (incluida la actual), usando solo datos pasados.
    cruzo_abajo = z_vals < -umbral_z
    cruzo_arriba = z_vals > umbral_z

    cruzo_abajo_reciente = (
        pd.Series(cruzo_abajo, index=idx)
        .rolling(window=vol_bars, min_periods=1)
        .max()
        .astype(bool)
        .to_numpy()
    )
    cruzo_arriba_reciente = (
        pd.Series(cruzo_arriba, index=idx)
        .rolling(window=vol_bars, min_periods=1)
        .max()
        .astype(bool)
        .to_numpy()
    )

    en_posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if en_posicion == 0:
            if valido and cruzo_abajo_reciente[i]:
                entradas_largo.iloc[i] = True
                en_posicion = 1
                barras_en_pos = 0
            elif valido and cruzo_arriba_reciente[i]:
                entradas_corto.iloc[i] = True
                en_posicion = -1
                barras_en_pos = 0
        elif en_posicion == 1:
            barras_en_pos += 1
            revertido = valido and abs(zi) < umbral_salida
            expirado = barras_en_pos >= hold_max
            if revertido or expirado or not valido:
                salidas_largo.iloc[i] = True
                en_posicion = 0
                barras_en_pos = 0
        elif en_posicion == -1:
            barras_en_pos += 1
            revertido = valido and abs(zi) < umbral_salida
            expirado = barras_en_pos >= hold_max
            if revertido or expirado or not valido:
                salidas_corto.iloc[i] = True
                en_posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto