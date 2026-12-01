import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (5, 30, "int"),
    "n_lookback": (50, 400, "int"),
    "pct_bajo": (0.05, 0.40, "float"),
    "pct_alto": (0.55, 0.95, "float"),
    "n_drift": (10, 100, "int"),
}


def indicators(df, n_vol, n_lookback, pct_bajo, pct_alto, n_drift):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    vol_real = log_ret.rolling(n_vol).std()

    pct_bajo_umbral = vol_real.rolling(n_lookback).quantile(pct_bajo)
    pct_alto_umbral = vol_real.rolling(n_lookback).quantile(pct_alto)

    sma_drift = close.rolling(n_drift).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_real"] = vol_real
    out["pct_bajo_umbral"] = pct_bajo_umbral
    out["pct_alto_umbral"] = pct_alto_umbral
    out["sma_drift"] = sma_drift
    return out


def generate_signals(df, n_vol, n_lookback, pct_bajo, pct_alto, n_drift):
    ind = indicators(df, n_vol, n_lookback, pct_bajo, pct_alto, n_drift)
    close = df["close"]

    vol_real = ind["vol_real"]
    pct_bajo_umbral = ind["pct_bajo_umbral"]
    pct_alto_umbral = ind["pct_alto_umbral"]
    sma_drift = ind["sma_drift"]

    valido = vol_real.notna() & pct_bajo_umbral.notna() & pct_alto_umbral.notna() & sma_drift.notna()

    regimen_tranquilo = vol_real < pct_bajo_umbral
    drift_alcista = close > sma_drift

    entries = valido & regimen_tranquilo & drift_alcista

    regimen_expandido = vol_real > pct_alto_umbral
    pierde_drift = close < sma_drift

    exits = valido & (regimen_expandido | pierde_drift)

    entries = entries.fillna(False)
    exits = exits.fillna(False)

    return entries, exits