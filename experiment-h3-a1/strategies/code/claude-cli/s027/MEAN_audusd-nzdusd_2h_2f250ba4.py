import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "salida_z": (0.1, 0.6, "float"),
    "corr_min": (0.3, 0.85, "float"),
    "max_hold": (5, 80, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, salida_z, corr_min, max_hold):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desviacion.replace(0.0, np.nan)

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()
    correlacion = ret_a.rolling(window=ventana, min_periods=ventana).corr(ret_b)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["correlacion"] = correlacion
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, salida_z, corr_min, max_hold):
    ind = indicators(df_a, df_b, ventana, umbral_z, salida_z, corr_min, max_hold)
    z = ind["z"]
    corr = ind["correlacion"]

    valido = z.notna() & corr.notna()
    estable = corr >= corr_min

    barato = valido & estable & (z < -umbral_z)
    caro = valido & estable & (z > umbral_z)

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    corr_vals = corr.to_numpy()
    barato_vals = barato.to_numpy()
    caro_vals = caro.to_numpy()
    valido_vals = valido.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    ent_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        z_i = z_vals[i]
        corr_i = corr_vals[i]
        es_valido = valido_vals[i]

        if posicion == 1:
            barras_en_posicion += 1
            ruptura = es_valido and corr_i < corr_min
            reversion = es_valido and ((z_i >= 0.0) or (abs(z_i) < salida_z))
            tiempo = barras_en_posicion >= max_hold
            if ruptura or reversion or tiempo:
                sal_l[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            ruptura = es_valido and corr_i < corr_min
            reversion = es_valido and ((z_i <= 0.0) or (abs(z_i) < salida_z))
            tiempo = barras_en_posicion >= max_hold
            if ruptura or reversion or tiempo:
                sal_c[i] = True
                posicion = 0
                barras_en_posicion = 0

        if posicion == 0:
            if barato_vals[i]:
                ent_l[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif caro_vals[i]:
                ent_c[i] = True
                posicion = -1
                barras_en_posicion = 0

    entradas_largo = pd.Series(ent_l, index=df_a.index)
    salidas_largo = pd.Series(sal_l, index=df_a.index)
    entradas_corto = pd.Series(ent_c, index=df_a.index)
    salidas_corto = pd.Series(sal_c, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto