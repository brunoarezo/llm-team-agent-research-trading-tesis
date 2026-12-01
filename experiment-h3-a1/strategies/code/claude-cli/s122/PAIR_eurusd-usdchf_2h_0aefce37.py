import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 150, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (10, 150, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Spread sintetico eurchf implicito: log(eurusd) + log(usdchf).
    # El dolar se cancela y queda el componente euro-franco anclado por el SNB.
    spread = np.log(close_a) + np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
        },
        index=close_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max)
    z = ind["z"]

    idx = z.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    n = len(z_vals)

    posicion = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            # Solo se evalua entrada sobre la barra cerrada actual.
            if zi < -umbral_entrada:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_entrada:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = (abs(zi) < umbral_salida) or (barras_en_posicion >= hold_max)
            if salir:
                if posicion == 1:
                    salidas_largo.iat[i] = True
                else:
                    salidas_corto.iat[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto