import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.5, "float"),
    "vol_ventana": (20, 200, "int"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_ventana, hold_max):
    # df_a = usdcad, df_b = usdchf
    common_index = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[common_index, "close"].astype(float)
    close_b = df_b.loc[common_index, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desviacion

    # Filtro de dispersión: la volatilidad del spread debe superar su propia mediana reciente
    vol_mediana = desviacion.rolling(window=vol_ventana, min_periods=vol_ventana).median()
    dispersion_ok = desviacion > vol_mediana

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "vol_mediana": vol_mediana,
            "dispersion_ok": dispersion_ok,
        },
        index=common_index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_ventana, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, vol_ventana, hold_max)
    idx = ind.index
    n = len(idx)

    z_vals = ind["z"].to_numpy(copy=True)
    disp_vals = ind["dispersion_ok"].to_numpy(copy=True)

    entrada_largo = [False] * n
    salida_largo = [False] * n
    entrada_corto = [False] * n
    salida_corto = [False] * n

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]
        di = bool(disp_vals[i])

        if np.isnan(zi):
            continue

        if position == 0:
            if di and zi < -umbral_entrada:
                position = 1
                bars_in_trade = 0
                entrada_largo[i] = True
            elif di and zi > umbral_entrada:
                position = -1
                bars_in_trade = 0
                entrada_corto[i] = True
        else:
            bars_in_trade += 1
            debe_salir = (abs(zi) < umbral_salida) or (bars_in_trade >= hold_max)
            if position == 1 and debe_salir:
                salida_largo[i] = True
                position = 0
                bars_in_trade = 0
            elif position == -1 and debe_salir:
                salida_corto[i] = True
                position = 0
                bars_in_trade = 0

    entradas_largo = pd.Series(entrada_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salida_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entrada_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salida_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto