import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lenta": (50, 300, "int"),
    "n_vol": (10, 60, "int"),
    "vol_max": (1.0, 2.5, "float"),
    "vol_panico": (1.5, 4.0, "float"),
}


def indicators(df, n_lenta, n_vol, vol_max, vol_panico):
    close = df["close"]

    sma_lenta = close.rolling(n_lenta, min_periods=n_lenta).mean()

    returns = close.pct_change()
    vol_real = returns.rolling(n_vol, min_periods=n_vol).std()
    vol_mediana = vol_real.rolling(500, min_periods=n_vol).median()

    ratio_vol = vol_real / vol_mediana

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["vol_real"] = vol_real
    out["vol_mediana"] = vol_mediana
    out["ratio_vol"] = ratio_vol
    out["tendencia_alcista"] = close > sma_lenta
    out["vol_ok"] = ratio_vol < vol_max
    out["vol_panico"] = ratio_vol > vol_panico

    return out


def generate_signals(df, n_lenta, n_vol, vol_max, vol_panico):
    close = df["close"]

    sma_lenta = close.rolling(n_lenta, min_periods=n_lenta).mean()

    returns = close.pct_change()
    vol_real = returns.rolling(n_vol, min_periods=n_vol).std()
    vol_mediana = vol_real.rolling(500, min_periods=n_vol).median()
    ratio_vol = vol_real / vol_mediana

    tendencia_alcista = close > sma_lenta
    tendencia_alcista_prev = tendencia_alcista.shift(1).fillna(False)

    vol_ok = ratio_vol < vol_max
    vol_panico_activo = ratio_vol > vol_panico

    cruce_alcista = tendencia_alcista & (~tendencia_alcista_prev)

    entries = cruce_alcista & vol_ok
    exits = (~tendencia_alcista) | vol_panico_activo

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    valid = sma_lenta.notna() & vol_real.notna() & vol_mediana.notna()
    entries = entries & valid
    exits = exits & valid

    return entries, exits