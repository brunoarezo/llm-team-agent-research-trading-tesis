import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (2, 12, "int"),
}


def _spread_z(df_a, df_b, lookback, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_a = log_a - log_a.shift(lookback)
    r_b = log_b - log_b.shift(lookback)

    spread = r_a - r_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv.replace(0.0, np.nan)

    return r_a, r_b, spread, media, desv, z


def _ventana_reapertura(index):
    # Primera(s) barra(s) tras el corte de la subasta europea (17:30-22:00 CET).
    # Se considera ventana de reapertura las horas 17 y 18 (hora de la barra,
    # asumiendo timestamps en CET/hora local del índice europeo).
    horas = index.hour
    return (horas == 17) | (horas == 18)


def indicators(df_a, df_b, lookback, ventana, umbral_z, umbral_salida, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    r_a, r_b, spread, media, desv, z = _spread_z(df_a, df_b, lookback, ventana)
    en_ventana = pd.Series(_ventana_reapertura(idx), index=idx)

    out = pd.DataFrame(index=idx)
    out["ret_a_acum"] = r_a
    out["ret_b_acum"] = r_b
    out["spread"] = spread
    out["spread_media"] = media
    out["spread_desv"] = desv
    out["z"] = z
    out["en_ventana_reapertura"] = en_ventana
    return out


def generate_signals(df_a, df_b, lookback, ventana, umbral_z, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, lookback, ventana, umbral_z, umbral_salida, hold_max)
    idx = ind.index

    z = ind["z"]
    en_ventana = ind["en_ventana_reapertura"]

    z_valido = z.notna()

    entradas_largo_raw = (z < -umbral_z) & en_ventana & z_valido
    entradas_corto_raw = (z > umbral_z) & en_ventana & z_valido

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.values
    z_ok = z_valido.values
    ent_largo_raw = entradas_largo_raw.values
    ent_corto_raw = entradas_corto_raw.values

    for i in range(n):
        if posicion == 0:
            if ent_largo_raw[i]:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif ent_corto_raw[i]:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            zi = z_vals[i] if z_ok[i] else np.nan
            reversion_completa = (not np.isnan(zi)) and (abs(zi) < umbral_salida)
            tiempo_agotado = barras_en_pos >= hold_max

            if posicion == 1 and (reversion_completa or tiempo_agotado):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (reversion_completa or tiempo_agotado):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto