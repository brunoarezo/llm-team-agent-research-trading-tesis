import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "pct_min_vol": (10.0, 40.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, pct_min_vol):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # r = log(usdcad) + log(audusd): el usd entra con signo opuesto en cada
    # pata, así que la suma cancela parcialmente la exposición al dólar.
    r = log_a + log_b

    media = r.rolling(window=ventana, min_periods=ventana).mean()
    std = r.rolling(window=ventana, min_periods=ventana).std()

    z = (r - media) / std

    # Percentil 25 de la desviación típica sobre las últimas 500 barras
    # (solo con datos ya observados, ventana móvil hacia atrás).
    vol_ventana = 500
    std_pct25 = std.rolling(window=vol_ventana, min_periods=ventana).quantile(
        pct_min_vol / 100.0
    )

    filtro_vol_ok = std > std_pct25

    out = pd.DataFrame(index=df_a.index)
    out["r"] = r
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["std_pct25"] = std_pct25
    out["filtro_vol_ok"] = filtro_vol_ok

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, pct_min_vol):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, pct_min_vol)

    z = ind["z"]
    filtro_vol_ok = ind["filtro_vol_ok"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    filtro_vals = filtro_vol_ok.to_numpy()

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        filtro_ok = bool(filtro_vals[i]) if not pd.isna(filtro_vals[i]) else False
        z_valido = not (zi != zi)  # not NaN

        if estado == 0:
            if z_valido and filtro_ok:
                if zi < -umbral_z:
                    entradas_largo.iloc[i] = True
                    estado = 1
                    barras_en_pos = 0
                elif zi > umbral_z:
                    entradas_corto.iloc[i] = True
                    estado = -1
                    barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            salir_por_reversion = z_valido and (abs(zi) < umbral_salida)
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            salir_por_reversion = z_valido and (abs(zi) < umbral_salida)
            salir_por_tiempo = barras_en_pos >= hold_max
            if salir_por_reversion or salir_por_tiempo:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto