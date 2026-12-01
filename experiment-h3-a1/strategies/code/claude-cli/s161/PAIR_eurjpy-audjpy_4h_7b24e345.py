import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "mult_pata": (1.2, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}

# Ventana fija (no libre) para medir el retorno reciente de cada pata y
# detectar si la dislocación viene de un solo cruce. No es un parámetro
# optimizable: es una constante de diseño del filtro.
_LOOKBACK_PATA = 3


def indicators(df_a, df_b, ventana, z_entrada, z_salida, mult_pata, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    ret_a = log_a - log_a.shift(_LOOKBACK_PATA)
    ret_b = log_b - log_b.shift(_LOOKBACK_PATA)

    abs_a = ret_a.abs()
    abs_b = ret_b.abs()
    mayor = np.maximum(abs_a, abs_b)
    menor = np.minimum(abs_a, abs_b)

    # Dislocación de una sola pata: el movimiento de la pata más móvil
    # supera en mult_pata veces al de la otra en la misma ventana corta.
    filtro_pata_unica = mayor > (mult_pata * menor)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["ret_pata_a"] = ret_a
    out["ret_pata_b"] = ret_b
    out["filtro_pata_unica"] = filtro_pata_unica
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, mult_pata, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, mult_pata, hold_max)
    z = ind["z"]
    filtro = ind["filtro_pata_unica"]

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(len(idx)):
        zi = z.iloc[i]
        fi = bool(filtro.iloc[i]) if pd.notna(filtro.iloc[i]) else False

        if pd.isna(zi):
            continue

        if posicion == 0:
            if fi and zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif fi and zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if abs(zi) < z_salida or barras_en_pos >= hold_max:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if abs(zi) < z_salida or barras_en_pos >= hold_max:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto