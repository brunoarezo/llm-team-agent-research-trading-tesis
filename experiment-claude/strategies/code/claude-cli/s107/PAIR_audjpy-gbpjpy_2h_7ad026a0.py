import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "percentil_vol_min": (5.0, 40.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_vol_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r = (log_a - log_b).reindex(df_a.index)

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    desv = r.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (r - media) / desv.replace(0.0, np.nan)

    vol_percentil_rank = desv.rolling(window=ventana, min_periods=ventana).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    out = pd.DataFrame(
        {
            "r": r,
            "media": media,
            "desv": desv,
            "z": z,
            "vol_percentil_rank": vol_percentil_rank,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_vol_min):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_vol_min)
    z = ind["z"]
    vol_ok = ind["vol_percentil_rank"] >= percentil_vol_min

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        vi = vol_ok_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if vi and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif vi and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto