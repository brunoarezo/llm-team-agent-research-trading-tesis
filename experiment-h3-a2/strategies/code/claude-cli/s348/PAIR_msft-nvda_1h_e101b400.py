import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "h_max": (5, 60, "int"),
}


def _zscore(df_a, df_b, ventana):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    log_spread = np.log(close_a) - np.log(close_b)
    media = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_spread.rolling(window=ventana, min_periods=ventana).std()

    z = (log_spread - media) / desv.replace(0, np.nan)
    return log_spread, media, desv, z, common_idx


def indicators(df_a, df_b, ventana, z_entrada, z_salida, h_max):
    log_spread, media, desv, z, common_idx = _zscore(df_a, df_b, ventana)

    out = pd.DataFrame(index=common_idx)
    out["log_spread"] = log_spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, h_max):
    log_spread, media, desv, z, common_idx = _zscore(df_a, df_b, ventana)

    # Señal se materializa con la sesión previa cerrada: usamos el z-score
    # de la barra anterior ya cerrada para decidir en la barra actual.
    z_prev = z.shift(1)

    entradas_largo = pd.Series(False, index=common_idx)
    salidas_largo = pd.Series(False, index=common_idx)
    entradas_corto = pd.Series(False, index=common_idx)
    salidas_corto = pd.Series(False, index=common_idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i, ts in enumerate(common_idx):
        zp = z_prev.iloc[i]

        salir_largo = False
        salir_corto = False
        entrar_largo = False
        entrar_corto = False

        if pd.notna(zp):
            if en_largo:
                barras_en_pos += 1
                if abs(zp) < z_salida or zp >= z_entrada or barras_en_pos >= h_max:
                    salir_largo = True
            elif en_corto:
                barras_en_pos += 1
                if abs(zp) < z_salida or zp <= -z_entrada or barras_en_pos >= h_max:
                    salir_corto = True

            # Si se cierra esta barra, se evalúa la apertura contraria en la
            # misma barra (el giro directo se ejecuta como salida+entrada,
            # nunca deja la posición anterior abierta un periodo más).
            puede_entrar = not en_largo and not en_corto
            if salir_largo:
                en_largo = False
                barras_en_pos = 0
                puede_entrar = True
            if salir_corto:
                en_corto = False
                barras_en_pos = 0
                puede_entrar = True

            if puede_entrar:
                if zp <= -z_entrada:
                    entrar_largo = True
                    en_largo = True
                    barras_en_pos = 0
                elif zp >= z_entrada:
                    entrar_corto = True
                    en_corto = True
                    barras_en_pos = 0

        entradas_largo.iloc[i] = entrar_largo
        salidas_largo.iloc[i] = salir_largo
        entradas_corto.iloc[i] = entrar_corto
        salidas_corto.iloc[i] = salir_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto