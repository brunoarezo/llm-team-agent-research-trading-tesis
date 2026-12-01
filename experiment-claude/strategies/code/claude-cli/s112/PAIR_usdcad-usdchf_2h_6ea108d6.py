import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "percentil_vol": (5, 40, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_vol):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    # Percentil de la desviación móvil dentro de las últimas 250 lecturas,
    # calculado solo con datos ya observados (rolling, sin mirar al futuro).
    def percentil_actual(ventana_vals):
        ultimo = ventana_vals[-1]
        if np.isnan(ultimo):
            return np.nan
        validos = ventana_vals[~np.isnan(ventana_vals)]
        if len(validos) == 0:
            return np.nan
        return (validos <= ultimo).mean() * 100.0

    desv_percentil = desv.rolling(window=250, min_periods=ventana).apply(
        percentil_actual, raw=True
    )

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "desv_percentil": desv_percentil,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_vol):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_vol)
    z = ind["z"]
    desv_percentil = ind["desv_percentil"]

    n = len(z)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    vol_ok = desv_percentil > percentil_vol

    # Estado: 0 = plano, 1 = largo el spread, -1 = corto el spread
    estado = 0
    barras_en_posicion = 0

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue
        vi = vol_ok_vals[i]

        if estado == 0:
            if vi and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                estado = 1
                barras_en_posicion = 0
            elif vi and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_posicion = 0
        elif estado == 1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_posicion = 0
        elif estado == -1:
            barras_en_posicion += 1
            if abs(zi) < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto