import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 200, "int"),
    "umbral_entrada": (1.5, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_max": (24, 72, "int"),
    "ventana_vol": (30, 70, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, ventana_vol):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()

    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    vol_a = df_a.loc[idx, "volume"]
    vol_b = df_b.loc[idx, "volume"]

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    vol_total = vol_a + vol_b
    vol_mediana = vol_total.rolling(window=ventana_vol, min_periods=ventana_vol).median()
    actividad_alta = vol_total > vol_mediana

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_total"] = vol_total
    out["vol_mediana"] = vol_mediana
    out["actividad_alta"] = actividad_alta

    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, ventana_vol):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, ventana_vol)

    z = ind["z"]
    actividad_alta = ind["actividad_alta"]

    n = len(ind)
    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    valido = z.notna() & actividad_alta.notna()

    señal_largo_bruta = valido & actividad_alta & (z < -umbral_entrada)
    señal_corto_bruta = valido & actividad_alta & (z > umbral_entrada)
    señal_salida_bruta = z.notna() & (z.abs() <= umbral_salida)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.to_numpy()
    entrada_largo_vals = señal_largo_bruta.to_numpy()
    entrada_corto_vals = señal_corto_bruta.to_numpy()
    salida_vals = señal_salida_bruta.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if np.isnan(z_vals[i]):
            continue

        if posicion == 0:
            if entrada_largo_vals[i]:
                posicion = 1
                barras_en_posicion = 0
                el[i] = True
            elif entrada_corto_vals[i]:
                posicion = -1
                barras_en_posicion = 0
                ec[i] = True
        elif posicion == 1:
            barras_en_posicion += 1
            if salida_vals[i] or barras_en_posicion >= hold_max:
                posicion = 0
                barras_en_posicion = 0
                sl[i] = True
        elif posicion == -1:
            barras_en_posicion += 1
            if salida_vals[i] or barras_en_posicion >= hold_max:
                posicion = 0
                barras_en_posicion = 0
                sc[i] = True

    entradas_largo = pd.Series(el, index=ind.index)
    salidas_largo = pd.Series(sl, index=ind.index)
    entradas_corto = pd.Series(ec, index=ind.index)
    salidas_corto = pd.Series(sc, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto