import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (20, 120, "int"),
    "k": (3, 15, "int"),
    "z": (1.0, 3.0, "float"),
    "lookback_vol": (100, 400, "int"),
    "pos_rango": (0.5, 0.9, "float"),
}


def indicators(df, n_tendencia, k, z, lookback_vol, pos_rango):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(n_tendencia).mean()
    sma_tendencia_prev = sma_tendencia.shift(n_tendencia)

    ret_k = close.pct_change(k)

    std_ret_k = ret_k.rolling(lookback_vol).std()

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["sma_tendencia_prev"] = sma_tendencia_prev
    out["ret_k"] = ret_k
    out["std_ret_k"] = std_ret_k
    out["pos_en_rango"] = pos_en_rango
    out["umbral_retroceso"] = -z * std_ret_k
    return out


def generate_signals(df, n_tendencia, k, z, lookback_vol, pos_rango):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(n_tendencia).mean()
    sma_tendencia_prev = sma_tendencia.shift(n_tendencia)

    ret_k = close.pct_change(k)
    std_ret_k = ret_k.rolling(lookback_vol).std()

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    tendencia_intacta = (close > sma_tendencia) & (sma_tendencia > sma_tendencia_prev)
    retroceso = ret_k < (-z * std_ret_k)

    entries = (tendencia_intacta & retroceso).fillna(False)

    desequilibrio_normalizado = (pos_en_rango >= pos_rango) & (ret_k > 0)
    stop_tendencia = close < sma_tendencia

    exits = (desequilibrio_normalizado | stop_tendencia).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits