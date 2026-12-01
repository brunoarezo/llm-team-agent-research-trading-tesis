import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "max_barras": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    # df_a = gdaxi, df_b = ni225
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    cumret_a = ret_a.rolling(ventana).sum()
    cumret_b = ret_b.rolling(ventana).sum()

    vol_a = ret_a.rolling(ventana).std()
    vol_b = ret_b.rolling(ventana).std()

    # retornos acumulados normalizados por su propia volatilidad reciente,
    # para hacer comparables la escala de dos índices distintos
    norm_a = cumret_a / vol_a.replace(0.0, np.nan)
    norm_b = cumret_b / vol_b.replace(0.0, np.nan)

    # spread = ni225 - gdaxi: spread bajo => ni225 ha quedado rezagado
    # frente a gdaxi durante el solape de sesiones (candidato a reversión)
    spread = norm_b - norm_a
    spread_media = spread.rolling(ventana).mean()
    spread_std = spread.rolling(ventana).std()
    zscore = (spread - spread_media) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "norm_a": norm_a,
            "norm_b": norm_b,
            "spread": spread,
            "spread_media": spread_media,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, max_barras)
    z = ind["zscore"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread (largo gdaxi/corto ni225), -1 = corto spread (largo ni225/corto gdaxi)
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if posicion == 0:
            # spread caro (ni225 relativamente fuerte frente a gdaxi) -> corto spread
            if zi >= umbral_entrada:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_pos = 0
            # spread barato (ni225 rezagado frente a gdaxi) -> largo spread
            elif zi <= -umbral_entrada:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_tiempo = barras_en_pos >= max_barras

            if posicion == 1:
                salir = (zi <= umbral_salida) or salir_por_tiempo
                if salir:
                    salidas_largo.iat[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                salir = (zi >= -umbral_salida) or salir_por_tiempo
                if salir:
                    salidas_corto.iat[i] = True
                    posicion = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto