import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (10, 100, "int"),      # ventana (en barras de 30min) para media/desvio del spread
    "z_entrada": (1.0, 3.0, "float"), # umbral de z-score para abrir el spread
    "z_salida": (0.1, 1.5, "float"),  # umbral de z-score (en valor absoluto) para cerrar por reversion
    "hold_max": (10, 150, "int"),     # barras maximas en posicion antes de forzar el cierre
}


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    # s_t = log(eurusd) + log(usdchf) ~ aproxima log(eurchf), cancelando la pata dolar
    spread = np.log(close_a) + np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desvio
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desvio": desvio,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max)
    z = ind["z"]

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    barra_entrada = -1

    for t in range(n):
        zt = z_vals[t]
        if np.isnan(zt):
            continue

        if posicion == 0:
            if zt < -z_entrada:
                # spread barato -> largo el spread (comprar eurusd, vender usdchf)
                posicion = 1
                barra_entrada = t
                entradas_largo.iloc[t] = True
            elif zt > z_entrada:
                # spread caro -> corto el spread (vender eurusd, comprar usdchf)
                posicion = -1
                barra_entrada = t
                entradas_corto.iloc[t] = True
        elif posicion == 1:
            barras_en_pos = t - barra_entrada
            if abs(zt) < z_salida or barras_en_pos >= hold_max:
                salidas_largo.iloc[t] = True
                posicion = 0
                barra_entrada = -1
        elif posicion == -1:
            barras_en_pos = t - barra_entrada
            if abs(zt) < z_salida or barras_en_pos >= hold_max:
                salidas_corto.iloc[t] = True
                posicion = 0
                barra_entrada = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto