import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_vol": (5, 30, "int"),
    "n_pct": (30, 150, "int"),
    "pct_bajo": (0.05, 0.35, "float"),
    "pct_salida": (0.45, 0.85, "float"),
    "n_ma": (10, 80, "int"),
}


def indicators(df, n_vol, n_pct, pct_bajo, pct_salida, n_ma):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    vol_real = log_ret.rolling(window=n_vol, min_periods=n_vol).std()

    umbral_bajo = vol_real.rolling(window=n_pct, min_periods=n_pct).quantile(pct_bajo)
    umbral_salida = vol_real.rolling(window=n_pct, min_periods=n_pct).quantile(pct_salida)

    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["vol_realizada"] = vol_real
    out["umbral_bajo"] = umbral_bajo
    out["umbral_salida"] = umbral_salida
    out["media_movil"] = ma
    out["close_sobre_ma"] = close - ma
    return out


def generate_signals(df, n_vol, n_pct, pct_bajo, pct_salida, n_ma):
    ind = indicators(df, n_vol, n_pct, pct_bajo, pct_salida, n_ma)
    close = df["close"]

    vol_real = ind["vol_realizada"]
    umbral_bajo = ind["umbral_bajo"]
    umbral_salida = ind["umbral_salida"]
    ma = ind["media_movil"]

    valido = vol_real.notna() & umbral_bajo.notna() & umbral_salida.notna() & ma.notna()

    estado_tranquilo = vol_real < umbral_bajo
    tendencia_alcista = close > ma

    entries = valido & estado_tranquilo & tendencia_alcista

    vol_expandida = valido & (vol_real > umbral_salida)
    caida_bajo_ma = valido & (close < ma)

    exits = vol_expandida | caida_bajo_ma

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits