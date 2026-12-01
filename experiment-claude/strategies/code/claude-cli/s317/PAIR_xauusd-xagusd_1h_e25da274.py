import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (3.0, 6.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _construir_base(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desviacion

    hora_utc = pd.Series(idx.hour, index=idx)
    en_franja = (hora_utc >= 13) & (hora_utc < 17)

    return pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "en_franja": en_franja,
        },
        index=idx,
    )


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    return _construir_base(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, umbral_stop, hold_max):
    base = _construir_base(df_a, df_b, ventana)
    z = base["z"]
    en_franja = base["en_franja"]
    idx = base.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    franja_vals = en_franja.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        franja = franja_vals[i]

        if np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if franja:
                if zi < -umbral_entrada:
                    entradas_largo.iat[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > umbral_entrada:
                    entradas_corto.iat[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False

            if abs(zi) < umbral_salida:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            elif abs(zi) > umbral_stop:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iat[i] = True
                else:
                    salidas_corto.iat[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto