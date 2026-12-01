import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 200, "int"),
    "n_reg": (50, 400, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "umbral_stop": (2.5, 5.0, "float"),
}


def indicators(df_a, df_b, n_z, n_reg, umbral_entrada, umbral_salida, umbral_stop):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = (log_a - log_b).reindex(close_a.index.union(close_b.index)).sort_index()
    spread = spread.loc[df_a.index.intersection(df_b.index)]
    # Alinear con el índice de df_a (los marcos ya vienen alineados por fecha/hora)
    spread = (log_a - log_b)

    media = spread.rolling(n_z, min_periods=n_z).mean()
    desviacion = spread.rolling(n_z, min_periods=n_z).std(ddof=0)

    z = (spread - media) / desviacion

    # Volatilidad del propio spread en la ventana n_z (para el filtro de régimen)
    vol_spread = desviacion

    # Percentil (rango) de la volatilidad actual dentro de las n_reg barras previas,
    # usando solo información pasada (rolling con la barra actual incluida, sin mirar futuro)
    def rango_percentil(x):
        if np.isnan(x[-1]):
            return np.nan
        actual = x[-1]
        pasados = x[~np.isnan(x)]
        if len(pasados) == 0:
            return np.nan
        return (pasados <= actual).sum() / len(pasados)

    percentil_vol = vol_spread.rolling(n_reg, min_periods=max(5, n_reg // 5)).apply(
        rango_percentil, raw=True
    )

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "vol_spread": vol_spread,
            "percentil_vol": percentil_vol,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_z, n_reg, umbral_entrada, umbral_salida, umbral_stop):
    ind = indicators(df_a, df_b, n_z, n_reg, umbral_entrada, umbral_salida, umbral_stop)
    z = ind["z"]
    percentil_vol = ind["percentil_vol"]

    valido = z.notna() & percentil_vol.notna()

    # Régimen sano: la volatilidad del spread no está en el decil superior histórico
    regimen_sano = percentil_vol < 0.9

    barato = valido & regimen_sano & (z < -umbral_entrada)
    caro = valido & regimen_sano & (z > umbral_entrada)

    entradas_largo = barato & ~caro
    entradas_corto = caro & ~barato

    salidas_por_reversion = valido & (z.abs() < umbral_salida)
    salidas_por_stop = valido & (z.abs() > umbral_stop)
    salidas = salidas_por_reversion | salidas_por_stop
    salidas = salidas.fillna(False)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)

    salidas_largo = salidas.copy()
    salidas_corto = salidas.copy()

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto