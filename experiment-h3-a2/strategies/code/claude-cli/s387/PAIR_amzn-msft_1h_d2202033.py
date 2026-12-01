import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (120, 600, "int"),
    "umbral_z_entrada": (1.3, 3.0, "float"),
    "umbral_z_salida": (0.1, 1.0, "float"),
    "hold_max": (20, 300, "int"),
    "percentil_disp_max": (0.80, 0.98, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, percentil_disp_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    # Filtro de dispersión: percentil histórico (hasta t, sin mirar futuro)
    # usando rolling rank expandido dentro de la ventana larga como referencia
    # de dispersión reciente vs su propio historial.
    desv_rank = desv.rolling(window=ventana, min_periods=ventana).apply(
        lambda x: (pd.Series(x).rank(pct=True).iloc[-1]) if len(x.dropna()) > 0 else np.nan,
        raw=False,
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["desv_rank"] = desv_rank
    return out


def generate_signals(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, percentil_disp_max):
    ind = indicators(df_a, df_b, ventana, umbral_z_entrada, umbral_z_salida, hold_max, percentil_disp_max)
    z = ind["z"]
    desv_rank = ind["desv_rank"]

    n = len(z)
    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    pos = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    disp_vals = desv_rank.values

    for i in range(n):
        zi = z_vals[i]
        di = disp_vals[i]
        valido = not (math.isnan(zi) or math.isnan(di))

        if pos == 0:
            if valido and di <= percentil_disp_max:
                if zi <= -umbral_z_entrada:
                    entradas_largo.iloc[i] = True
                    pos = 1
                    barras_en_pos = 0
                elif zi >= umbral_z_entrada:
                    entradas_corto.iloc[i] = True
                    pos = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            if pos == 1:
                salir = (valido and abs(zi) <= umbral_z_salida) or (barras_en_pos >= hold_max)
                if salir:
                    salidas_largo.iloc[i] = True
                    pos = 0
                    barras_en_pos = 0
            elif pos == -1:
                salir = (valido and abs(zi) <= umbral_z_salida) or (barras_en_pos >= hold_max)
                if salir:
                    salidas_corto.iloc[i] = True
                    pos = 0
                    barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto