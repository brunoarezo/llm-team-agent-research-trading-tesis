import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 80, "int"),
    "vol_max": (50.0, 95.0, "float"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    ratio = log_a - log_b

    media = ratio.rolling(ventana, min_periods=ventana).mean()
    desv = ratio.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (ratio - media) / desv.replace(0.0, np.nan)

    # percentil de la dispersión reciente sobre las últimas 4*ventana barras,
    # calculado solo con datos pasados (rolling, sin mirar al futuro)
    ventana_larga = 4 * ventana
    vol_pct = desv.rolling(ventana_larga, min_periods=ventana_larga).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    out = pd.DataFrame(index=df_a.index)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_pct"] = vol_pct
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_max)
    z = ind["z"]
    vol_pct = ind["vol_pct"]

    n = len(z)
    index = z.index

    entradas_largo = pd.Series(False, index=index)
    salidas_largo = pd.Series(False, index=index)
    entradas_corto = pd.Series(False, index=index)
    salidas_corto = pd.Series(False, index=index)

    filtro_vol = vol_pct < (vol_max / 100.0)

    valido = z.notna() & filtro_vol.notna()

    z_vals = z.values
    filtro_vals = filtro_vol.values
    valido_vals = valido.values

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valido_vals[i]:
            # sin datos suficientes: no operar, pero si ya hay posición
            # abierta se mantiene (no forzamos salida por falta de filtro)
            if posicion != 0:
                barras_en_pos += 1
            continue

        zi = z_vals[i]
        vol_ok = filtro_vals[i]

        if posicion == 0:
            if vol_ok and zi < -entry_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vol_ok and zi > entry_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto