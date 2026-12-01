import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (12, 168, "int"),
    "h_ancho": (2, 10, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = (log_a - log_b).reindex(df_a.index)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, h_ancho):
    spread, media, desv, z = _spread_zscore(df_a, df_b, ventana)

    h_ini = 12  # inicio fijo del solape de liquidez (12:00 UTC), en horas
    hora_utc = pd.Series(df_a.index.hour, index=df_a.index)
    fin_ventana = (h_ini + h_ancho) % 24
    if fin_ventana > h_ini:
        en_solape = (hora_utc >= h_ini) & (hora_utc < fin_ventana)
    else:
        # la ventana cruza medianoche
        en_solape = (hora_utc >= h_ini) | (hora_utc < fin_ventana)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z
    out["en_solape"] = en_solape
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, h_ancho):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, h_ancho)
    z = ind["zscore"]
    en_solape = ind["en_solape"]

    n = len(df_a.index)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    solape_vals = en_solape.to_numpy()

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if estado == 0:
            if valido and solape_vals[i]:
                if zi < -umbral_entrada:
                    entradas_largo[i] = True
                    estado = 1
                    barras_en_posicion = 0
                elif zi > umbral_entrada:
                    entradas_corto[i] = True
                    estado = -1
                    barras_en_posicion = 0
        elif estado == 1:
            barras_en_posicion += 1
            if (valido and abs(zi) < umbral_salida) or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            if (valido and abs(zi) < umbral_salida) or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                estado = 0
                barras_en_posicion = 0

    return (
        pd.Series(entradas_largo, index=df_a.index),
        pd.Series(salidas_largo, index=df_a.index),
        pd.Series(entradas_corto, index=df_a.index),
        pd.Series(salidas_corto, index=df_a.index),
    )