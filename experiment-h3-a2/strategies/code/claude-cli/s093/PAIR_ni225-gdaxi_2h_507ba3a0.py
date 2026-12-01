import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
    "hora_limite_asia": (4, 10, "int"),
}


def _residuo_z(df_a, df_b, ventana):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    media_a = log_a.rolling(window=ventana, min_periods=ventana).mean()
    media_b = log_b.rolling(window=ventana, min_periods=ventana).mean()

    residuo = (log_a - media_a) - (log_b - media_b)

    media_z = residuo.rolling(window=ventana, min_periods=ventana).mean()
    desv_z = residuo.rolling(window=ventana, min_periods=ventana).std()

    z = (residuo - media_z) / desv_z.replace(0.0, np.nan)

    return residuo, media_z, desv_z, z


def indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, hold_max, hora_limite_asia):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    residuo, media_z, desv_z, z = _residuo_z(df_a, df_b, ventana)

    # Ventana horaria en la que Tokio ya cotizó y Fráncfort todavía no
    # (usamos la hora de la propia barra, información ya conocida al cierre de la barra).
    hora = pd.Series(df_a.index.hour, index=df_a.index)
    ventana_asiatica = hora < hora_limite_asia

    out = pd.DataFrame(index=idx)
    out["residuo"] = residuo
    out["media_z"] = media_z
    out["desv_z"] = desv_z
    out["z"] = z
    out["ventana_asiatica"] = ventana_asiatica
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, hold_max, hora_limite_asia):
    ind = indicators(df_a, df_b, ventana, umbral_entrada_z, umbral_salida_z, hold_max, hora_limite_asia)
    idx = ind.index

    z = ind["z"]
    ventana_asiatica = ind["ventana_asiatica"]

    z_valido = z.notna()

    entradas_largo = (z < -umbral_entrada_z) & ventana_asiatica & z_valido
    entradas_corto = (z > umbral_entrada_z) & ventana_asiatica & z_valido

    # Exclusividad garantizada por umbrales opuestos (no pueden cumplirse ambos a la vez)

    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    entradas_largo_final = pd.Series(False, index=idx)
    entradas_corto_final = pd.Series(False, index=idx)

    for i, ts in enumerate(idx):
        z_i = z.iloc[i]
        z_ok = z_valido.iloc[i]

        if en_largo:
            barras_en_pos += 1
            sale = (z_ok and abs(z_i) < umbral_salida_z) or (barras_en_pos >= hold_max)
            if sale:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            sale = (z_ok and abs(z_i) < umbral_salida_z) or (barras_en_pos >= hold_max)
            if sale:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if entradas_largo.iloc[i]:
                entradas_largo_final.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto.iloc[i]:
                entradas_corto_final.iloc[i] = True
                en_corto = True
                barras_en_pos = 0

    return entradas_largo_final, salidas_largo, entradas_corto_final, salidas_corto