import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "ventana_vol": (20, 120, "float"),
    "pct_vol_max": (0.5, 0.95, "float"),
}


def _spread_zscore(df_a, df_b, ventana):
    ventana = int(round(ventana))
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media) / desv.replace(0.0, np.nan)
    return s, media, desv, z


def indicators(df_a, df_b, ventana, z_entrada, z_salida, ventana_vol, pct_vol_max):
    ventana_vol_int = int(round(ventana_vol))

    s, media, desv, z = _spread_zscore(df_a, df_b, ventana)

    # Volatilidad del residuo: desviación rodante de s sobre ventana_vol barras.
    vol = s.rolling(window=ventana_vol_int, min_periods=ventana_vol_int).std()

    # Percentil histórico EXPANDIDO de la volatilidad actual, usando solo
    # información hasta la barra actual inclusive (no futura): para cada
    # barra t, qué fracción de las observaciones de vol en [0, t] son <= vol[t].
    min_hist = max(ventana_vol_int, 5)

    def _causal_pct_rank(window_vals):
        last = window_vals[-1]
        if np.isnan(last):
            return np.nan
        valid = window_vals[~np.isnan(window_vals)]
        if valid.size == 0:
            return np.nan
        return float((valid <= last).mean())

    pct_vol = vol.expanding(min_periods=min_hist).apply(_causal_pct_rank, raw=True)

    out = pd.DataFrame(
        {
            "s": s,
            "media": media,
            "desv": desv,
            "z": z,
            "vol": vol,
            "pct_vol": pct_vol,
        },
        index=s.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, ventana_vol, pct_vol_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, ventana_vol, pct_vol_max)

    z = ind["z"]
    pct_vol = ind["pct_vol"]

    valid = z.notna() & pct_vol.notna()
    dispersion_estable = valid & (pct_vol <= pct_vol_max)

    entradas_largo = valid & dispersion_estable & (z < -z_entrada)
    entradas_corto = valid & dispersion_estable & (z > z_entrada)

    salidas_largo = valid & (z >= -z_salida)
    salidas_corto = valid & (z <= z_salida)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Exclusividad estricta entre las cuatro señales en la misma barra.
    choque_entrada = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~choque_entrada
    entradas_corto = entradas_corto & ~choque_entrada

    entradas_largo = entradas_largo & ~entradas_corto
    salidas_largo = salidas_largo & ~entradas_largo
    salidas_corto = salidas_corto & ~entradas_corto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto