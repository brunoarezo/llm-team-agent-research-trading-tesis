import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.1, 0.75, "float"),
    "hold_max": (15, 150, "int"),
    "tol_pendiente": (0.1, 1.5, "float"),
}


def _spread_alineado(df_a, df_b):
    """Alinea las dos patas por índice de tiempo y calcula el log-spread."""
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]
    spread = np.log(a["close"]) - np.log(b["close"])
    return spread, idx


def indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, tol_pendiente):
    spread, idx = _spread_alineado(df_a, df_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()
    sigma_valida = sigma.replace(0, np.nan)
    z = (spread - media) / sigma_valida

    # Pendiente de la media sobre medio periodo de ventana, normalizada por sigma,
    # para filtrar entradas cuando el spread está en deriva de régimen.
    medio_ventana = max(int(ventana // 2), 1)
    pendiente = media.diff(medio_ventana)
    pendiente_norm = pendiente.abs() / sigma_valida
    plano = (pendiente_norm < tol_pendiente).astype(float)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "sigma": sigma,
            "z": z,
            "pendiente": pendiente,
            "pendiente_norm": pendiente_norm,
            "plano": plano,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_salida, hold_max, tol_pendiente):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_salida, hold_max, tol_pendiente)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = ind["z"].to_numpy()
    plano_vals = ind["plano"].to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(len(idx)):
        z_t = z_vals[i]
        plano_t = plano_vals[i]

        if np.isnan(z_t) or np.isnan(plano_t):
            continue

        if posicion == 0:
            es_plano = plano_t >= 0.5
            if es_plano and z_t < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif es_plano and z_t > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salir = False

            if posicion == 1 and z_t >= -z_salida:
                salir = True
            elif posicion == -1 and z_t <= z_salida:
                salir = True
            elif barras_en_posicion >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto