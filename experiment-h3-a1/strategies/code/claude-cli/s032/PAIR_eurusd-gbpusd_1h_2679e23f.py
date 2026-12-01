import numpy as np
import pandas as pd

# --- Contrato de la estrategia de pares: eurusd (A) vs gbpusd (B) --- #
# Idea: comprar/vender el spread log(eurusd) - log(gbpusd) cuando se
# dislocación respecto a su media de varias semanas, filtrando episodios
# de régimen de volatilidad roto.

# Multiplicador fijo del filtro de régimen de volatilidad. No se expone como
# parámetro libre porque no cambia el "qué" se opera (spread vs su media),
# solo un guardarraíl de sanidad; mantenerlo fijo evita superar el máximo
# de 5 parámetros permitido por el contrato.
VOL_MAX = 1.8

PARAM_SPACE = {
    "ventana_larga": (200, 1200, "int"),   # ~1 a 7 semanas de barras 1h
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "hold_max": (100, 1000, "int"),
}


def indicators(df_a, df_b, ventana_larga, z_entrada, z_salida, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(ventana_larga, min_periods=ventana_larga).mean()
    desv = spread.rolling(ventana_larga, min_periods=ventana_larga).std()

    z = (spread - media) / desv

    # Mediana histórica de la propia desviación típica, para detectar
    # regímenes de volatilidad rota (desv actual muy por encima de lo normal).
    vol_mediana = desv.rolling(ventana_larga, min_periods=ventana_larga).median()
    vol_ratio = desv / vol_mediana

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "vol_mediana": vol_mediana,
            "vol_ratio": vol_ratio,
        },
        index=spread.index,
    )
    return out


def generate_signals(df_a, df_b, ventana_larga, z_entrada, z_salida, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana_larga, z_entrada, z_salida, z_stop, hold_max)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    z_vals = z.to_numpy()
    vol_vals = vol_ratio.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        voli = vol_vals[i]

        if np.isnan(zi):
            continue

        regime_ok = (not np.isnan(voli)) and (voli <= VOL_MAX)

        if position == 0:
            if regime_ok and zi <= -z_entrada:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif regime_ok and zi >= z_entrada:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

        elif position == 1:
            bars_in_pos += 1
            if abs(zi) <= z_salida or zi <= -z_stop or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if abs(zi) <= z_salida or zi >= z_stop or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto