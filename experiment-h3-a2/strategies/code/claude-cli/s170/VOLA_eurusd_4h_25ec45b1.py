import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (10, 40, "int"),
    "z_entrada": (1.2, 2.8, "float"),
    "n_vol": (5, 30, "int"),
    "mult_vol": (1.2, 3.0, "float"),
    "extra_stop": (0.5, 3.0, "float"),
}


def indicators(df, n_media, z_entrada, n_vol, mult_vol, extra_stop):
    close = df["close"]

    # Referencia de largo plazo y desviación normalizada (z-score)
    media = close.rolling(n_media).mean()
    std = close.rolling(n_media).std()
    z = (close - media) / std

    # Volatilidad realizada de corto plazo (retornos) y su nivel "normal"
    # de referencia (mediana rodante de 250 barras, sin usar datos futuros)
    returns = close.pct_change()
    vol_realizada = returns.rolling(n_vol).std()
    vol_mediana_250 = vol_realizada.rolling(250, min_periods=n_vol).median()
    vol_ratio = vol_realizada / vol_mediana_250

    umbral_stop = -(z_entrada + extra_stop)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["std"] = std
    out["z"] = z
    out["vol_realizada"] = vol_realizada
    out["vol_mediana_250"] = vol_mediana_250
    out["vol_ratio"] = vol_ratio
    out["umbral_entrada"] = -z_entrada
    out["umbral_stop"] = umbral_stop
    return out


def generate_signals(df, n_media, z_entrada, n_vol, mult_vol, extra_stop):
    ind = indicators(df, n_media, z_entrada, n_vol, mult_vol, extra_stop)
    z = ind["z"]
    vol_ratio = ind["vol_ratio"]

    validos = z.notna() & vol_ratio.notna()

    # Entrada: sobreextensión negativa extrema, pero en entorno de
    # volatilidad "normal" (no una dislocación estructural en curso)
    entries = validos & (z < -z_entrada) & (vol_ratio <= mult_vol)

    # Salida: reversión completa (cruce de la media, z >= 0) o
    # invalidación de la premisa (la desviación se convierte en tendencia)
    exits = validos & ((z >= 0) | (z < -(z_entrada + extra_stop)))

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits