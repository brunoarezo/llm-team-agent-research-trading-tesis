import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_ventana": (20, 150, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (5, 50, "int"),
    "vol_percentil": (0.5, 0.95, "float"),
}


def indicators(df_a, df_b, z_ventana, z_entrada, z_salida, hold_max, vol_percentil):
    close_a = df_a["close"]
    close_b = df_b["close"]

    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx].sort_index()
    close_b = close_b.loc[idx].sort_index()

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=z_ventana, min_periods=z_ventana).mean()
    desvio = spread.rolling(window=z_ventana, min_periods=z_ventana).std()

    zscore = (spread - media) / desvio.replace(0.0, np.nan)

    # percentil alto reciente de la propia desviación típica, calculado solo
    # con datos pasados (expanding, sin mirar al futuro)
    desvio_percentil = desvio.expanding(min_periods=z_ventana).quantile(vol_percentil)
    regimen_ok = desvio <= desvio_percentil

    df = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desvio": desvio,
            "zscore": zscore,
            "desvio_percentil": desvio_percentil,
            "regimen_ok": regimen_ok,
        },
        index=idx,
    )
    return df


def generate_signals(df_a, df_b, z_ventana, z_entrada, z_salida, hold_max, vol_percentil):
    ind = indicators(df_a, df_b, z_ventana, z_entrada, z_salida, hold_max, vol_percentil)
    zscore = ind["zscore"]
    regimen_ok = ind["regimen_ok"].fillna(False)

    n = len(zscore)
    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    estado = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = zscore.values
    reg_vals = regimen_ok.values

    for i in range(n):
        z = z_vals[i]
        valido = not math.isnan(z) if z is not None else False
        try:
            valido = valido and not np.isnan(z)
        except TypeError:
            valido = False

        if estado == 0:
            if valido and reg_vals[i]:
                if z < -z_entrada:
                    entradas_largo.iloc[i] = True
                    estado = 1
                    barras_en_pos = 0
                elif z > z_entrada:
                    entradas_corto.iloc[i] = True
                    estado = -1
                    barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            salir_por_reversion = valido and z >= -z_salida
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            salir_por_reversion = valido and z <= z_salida
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto