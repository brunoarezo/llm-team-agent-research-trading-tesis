import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lenta": (80, 300, "int"),
    "n_corta": (10, 40, "int"),
    "n_pend": (10, 60, "int"),
    "k_vol": (0.8, 1.5, "float"),
    "k_pull": (0.3, 2.0, "float"),
}


def indicators(df, n_lenta, n_corta, n_pend, k_vol, k_pull):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_lenta = close.rolling(n_lenta).mean()
    sma_corta = close.rolling(n_corta).mean()
    sma_lenta_ref = sma_lenta.shift(n_pend)
    tenencia_positiva = sma_lenta > sma_lenta_ref

    log_ret = np.log(close / close.shift(1))
    vol_corta = log_ret.rolling(24).std()
    vol_mediana = vol_corta.rolling(n_lenta).median()
    vol_ratio = vol_corta / vol_mediana

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(24).mean()

    pullback_dist = (sma_corta - close) / atr

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["sma_corta"] = sma_corta
    out["sma_lenta_ref"] = sma_lenta_ref
    out["vol_corta"] = vol_corta
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    out["pullback_dist"] = pullback_dist
    return out


def generate_signals(df, n_lenta, n_corta, n_pend, k_vol, k_pull):
    ind = indicators(df, n_lenta, n_corta, n_pend, k_vol, k_pull)
    close = df["close"]

    tenencia_positiva = ind["sma_lenta"] > ind["sma_lenta_ref"]
    calma = ind["vol_ratio"] < k_vol
    retroceso = ind["pullback_dist"] >= k_pull

    valid = (
        ind["sma_lenta"].notna()
        & ind["sma_lenta_ref"].notna()
        & ind["vol_ratio"].notna()
        & ind["atr"].notna()
        & (ind["atr"] > 0)
    )

    entries = tenencia_positiva & calma & retroceso & valid
    entries = entries.fillna(False)

    romper_estructura = close < ind["sma_lenta"]
    desarme_vol = ind["vol_ratio"] > (2 * k_vol)
    vuelve_sobre_corta = close > ind["sma_corta"]

    exits = (vuelve_sobre_corta | romper_estructura | desarme_vol).fillna(False)

    return entries, exits