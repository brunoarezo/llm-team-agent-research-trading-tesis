import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "hold_max": (3, 40, "int"),
    "filtro_vol": (0.5, 1.5, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, filtro_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    std = spread.rolling(ventana, min_periods=ventana).std()
    std_seguro = std.mask(std == 0, np.nan)
    z = (spread - media) / std_seguro

    ventana_larga = ventana * 3
    std_mediana = std.rolling(ventana_larga, min_periods=ventana_larga).median()
    std_mediana_segura = std_mediana.mask(std_mediana == 0, np.nan)
    dispersion_ratio = std / std_mediana_segura

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "std": std,
            "z": z,
            "std_mediana": std_mediana,
            "dispersion_ratio": dispersion_ratio,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, filtro_vol):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, filtro_vol)
    z = ind["z"]
    dispersion_ok = ind["dispersion_ratio"] > filtro_vol

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    disp_vals = dispersion_ok.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        di = bool(disp_vals[i])
        valido = not np.isnan(zi)

        if posicion == 0:
            if valido and di and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif valido and di and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if (valido and abs(zi) < umbral_salida) or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if (valido and abs(zi) < umbral_salida) or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto