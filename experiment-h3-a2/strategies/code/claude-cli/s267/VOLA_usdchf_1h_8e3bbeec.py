import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (5, 20, "int"),
    "caida_atr": (1.0, 4.0, "float"),
    "atr_period": (7, 21, "int"),
    "hold_max": (10, 60, "int"),
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_period).mean()


def indicators(df, n_caida, caida_atr, atr_period, hold_max):
    atr = _atr(df, atr_period)
    ret_acum = df["close"] - df["close"].shift(n_caida)
    rango = df["high"] - df["low"]
    rango_prev = rango.shift(1)
    rango_close_low = df["close"] - df["low"]
    rechazo_frac = rango_close_low / rango.replace(0, np.nan)
    sma_salida = df["close"].rolling(n_caida * 2).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_acum"] = ret_acum
    out["umbral_caida"] = -caida_atr * atr
    out["rango"] = rango
    out["rango_prev"] = rango_prev
    out["rechazo_frac"] = rechazo_frac
    out["sma_salida"] = sma_salida
    return out


def generate_signals(df, n_caida, caida_atr, atr_period, hold_max):
    ind = indicators(df, n_caida, caida_atr, atr_period, hold_max)

    caida_fuerte = ind["ret_acum"] < ind["umbral_caida"]
    contraccion = ind["rango"] < ind["rango_prev"]
    rechazo = ind["rechazo_frac"] > 0.5

    entries = (caida_fuerte & contraccion & rechazo).fillna(False)

    sma_exit = (df["close"] > ind["sma_salida"]).fillna(False)

    exits = pd.Series(False, index=df.index)
    entry_idx = np.where(entries.values)[0]
    n = len(df)
    for i in entry_idx:
        limite = min(i + hold_max, n - 1)
        salida_idx = None
        for j in range(i + 1, limite + 1):
            if sma_exit.iloc[j]:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite
        exits.iloc[salida_idx] = True

    return entries, exits