import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_cierre": (0.05, 0.45, "float"),
    "caida_atr": (0.3, 1.8, "float"),
    "atr_n": (10, 40, "int"),
    "vol_mult": (1.1, 2.5, "float"),
    "hold_barras": (1, 5, "int"),
}


def indicators(df, pos_cierre, caida_atr, atr_n, vol_mult, hold_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rango = high - low
    rango_safe = rango.replace(0, np.nan)

    pos_en_rango = (close - low) / rango_safe

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    retorno_barra = close - open_
    caida_absoluta = (-retorno_barra).clip(lower=0)

    vol_mediana = volume.rolling(50, min_periods=50).median().shift(1)

    out = pd.DataFrame(index=df.index)
    out["pos_en_rango"] = pos_en_rango
    out["atr"] = atr
    out["caida_absoluta"] = caida_absoluta
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = volume / vol_mediana
    out["caida_umbral"] = caida_atr * atr
    return out


def generate_signals(df, pos_cierre, caida_atr, atr_n, vol_mult, hold_barras):
    ind = indicators(df, pos_cierre, caida_atr, atr_n, vol_mult, hold_barras)

    cond_pos = ind["pos_en_rango"] < pos_cierre
    cond_caida = ind["caida_absoluta"] > ind["caida_umbral"]
    cond_vol = ind["vol_ratio"] > vol_mult

    setup = cond_pos & cond_caida & cond_vol
    setup = setup.fillna(False)

    entries = setup.copy()
    exits = pd.Series(False, index=df.index)

    high = df["high"]
    entry_idx = np.where(entries.values)[0]
    n = len(df)

    for i in entry_idx:
        max_hold_idx = min(i + hold_barras, n - 1)
        barrera_superior = high.iloc[i]

        exit_idx = max_hold_idx
        for j in range(i + 1, max_hold_idx + 1):
            if df["close"].iloc[j] > barrera_superior:
                exit_idx = j
                break

        exits.iloc[exit_idx] = True

    return entries, exits