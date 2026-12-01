import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_banda": (10, 60, "int"),
    "k_banda": (1.0, 3.0, "float"),
    "n_vol": (5, 40, "int"),
    "vol_pct": (50.0, 90.0, "float"),
    "n_filtro": (50, 300, "int"),
}


def indicators(df, n_banda, k_banda, n_vol, vol_pct, n_filtro):
    close = df["close"]

    media_banda = close.rolling(n_banda).mean()
    std_banda = close.rolling(n_banda).std()
    banda_inferior = media_banda - k_banda * std_banda

    retornos = close.pct_change()
    vol_realizada = retornos.rolling(n_vol).std()
    vol_umbral = vol_realizada.rolling(500, min_periods=50).quantile(vol_pct / 100.0)

    media_filtro = close.rolling(n_filtro).mean()

    out = pd.DataFrame(index=df.index)
    out["media_banda"] = media_banda
    out["std_banda"] = std_banda
    out["banda_inferior"] = banda_inferior
    out["vol_realizada"] = vol_realizada
    out["vol_umbral"] = vol_umbral
    out["media_filtro"] = media_filtro
    return out


def generate_signals(df, n_banda, k_banda, n_vol, vol_pct, n_filtro):
    close = df["close"]
    ind = indicators(df, n_banda, k_banda, n_vol, vol_pct, n_filtro)

    cond_sobreextension = close < ind["banda_inferior"]
    cond_vol_contenida = ind["vol_realizada"] < ind["vol_umbral"]
    cond_estructural = close > ind["media_filtro"]

    entradas = cond_sobreextension & cond_vol_contenida & cond_estructural
    entradas = entradas.fillna(False)

    salidas = (close >= ind["media_banda"]).fillna(False)

    return entradas, salidas