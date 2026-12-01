import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (40, 400, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.2, 1.5, "float"),
    "z_stop": (2.5, 6.0, "float"),
}


def _spread_zscore(df_a, df_b, ventana):
    """Log-spread de las dos patas y su z-score sobre ventana móvil pasada."""
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    zscore = (spread - media) / desviacion
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    return spread, media, desviacion, zscore


def indicators(df_a, df_b, ventana, umbral_z=None, z_entrada=None, z_salida=None, z_stop=None):
    # NOTA: los parámetros de umbral no alteran el cálculo de los indicadores
    # continuos (solo la lectura de señales), pero se declaran explícitos por
    # contrato salvo `ventana`, que sí determina el spread/media/std/zscore.
    spread, media, desviacion, zscore = _spread_zscore(df_a, df_b, ventana)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
        }
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_stop):
    spread, media, desviacion, zscore = _spread_zscore(df_a, df_b, ventana)

    # Se ordenan los tres umbrales para que salida < entrada < stop siempre,
    # sea cual sea la combinación de parámetros muestreada.
    z_entrada_ef = z_entrada
    z_salida_ef = min(z_salida, z_entrada_ef - 1e-3)
    z_salida_ef = max(z_salida_ef, 1e-3)
    z_stop_ef = max(z_stop, z_entrada_ef + 1e-3)

    z = zscore
    z_prev = z.shift(1)
    z_prev2 = z.shift(2)

    # El z-score deja de ampliarse: primer cierre en que sube respecto al
    # anterior, tras venir bajando (o siendo el primer dato disponible).
    dejo_de_caer = (z > z_prev) & (z_prev <= z_prev2)
    # Simétrico: primer cierre en que baja respecto al anterior, tras subir.
    dejo_de_subir = (z < z_prev) & (z_prev >= z_prev2)

    # --- Lado barato del spread (largo audusd / corto nzdusd) ---
    entradas_largo = (z < -z_entrada_ef) & (z > -z_stop_ef) & dejo_de_caer

    salidas_largo = (z <= -z_stop_ef) | ((z >= -z_salida_ef) & (z < 0))

    # --- Lado caro del spread (corto audusd / largo nzdusd) ---
    entradas_corto = (z > z_entrada_ef) & (z < z_stop_ef) & dejo_de_subir

    salidas_corto = (z >= z_stop_ef) | ((z <= z_salida_ef) & (z >= 0))

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto