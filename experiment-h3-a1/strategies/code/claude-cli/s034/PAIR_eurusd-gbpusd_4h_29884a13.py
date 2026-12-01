import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (120, 720, "int"),
    "umbral_z": (1.5, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (3.5, 6.0, "float"),
}


def _spread_zscore(df_a, df_b, n_z):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=n_z, min_periods=n_z).mean()
    desv = spread.rolling(window=n_z, min_periods=n_z).std(ddof=0)

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, n_z, umbral_z, umbral_salida, umbral_stop):
    return _spread_zscore(df_a, df_b, n_z)


def generate_signals(df_a, df_b, n_z, umbral_z, umbral_salida, umbral_stop):
    ind = _spread_zscore(df_a, df_b, n_z)
    z = ind["z"]

    valido = z.notna()

    # Zona de entrada: divergencia amplia pero todavia dentro del stop
    # estructural (evita que entrada y salida por stop coincidan en la
    # misma barra, ya que umbral_stop > umbral_z siempre por diseno del
    # espacio de parametros).
    entradas_largo = valido & (z < -umbral_z) & (z >= -umbral_stop)
    entradas_corto = valido & (z > umbral_z) & (z <= umbral_stop)

    # Salida por reversion hacia el ancla larga, o cierre forzado si el
    # residuo rompe la banda estructural (repreciacion del diferencial).
    salidas_largo = valido & ((z > -umbral_salida) | (z <= -umbral_stop))
    salidas_corto = valido & ((z < umbral_salida) | (z >= umbral_stop))

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto