import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_periodo": (7, 21, "int"),
    "vol_lookback": (30, 120, "int"),
    "ma_periodo": (10, 50, "int"),
    "canal_periodo": (10, 50, "int"),
    "retroceso_max": (0.5, 2.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_periodo, vol_lookback, ma_periodo, canal_periodo, retroceso_max):
    tr = _true_range(df)
    atr = tr.rolling(atr_periodo).mean()

    atr_mediana = atr.rolling(vol_lookback).median()
    vol_contenida = atr < atr_mediana

    ma = df["close"].rolling(ma_periodo).mean()

    canal_max = df["high"].rolling(canal_periodo).max()
    retroceso = canal_max - df["close"]
    retroceso_en_atr = retroceso / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_mediana"] = atr_mediana
    out["vol_contenida"] = vol_contenida.astype(float)
    out["ma"] = ma
    out["canal_max"] = canal_max
    out["retroceso"] = retroceso
    out["retroceso_en_atr"] = retroceso_en_atr
    out["retroceso_max"] = retroceso_max

    return out


def generate_signals(df, atr_periodo, vol_lookback, ma_periodo, canal_periodo, retroceso_max):
    ind = indicators(df, atr_periodo, vol_lookback, ma_periodo, canal_periodo, retroceso_max)

    vol_contenida = ind["vol_contenida"] == 1.0
    carry_intacto = df["close"] > ind["ma"]
    retroceso_contenido = ind["retroceso_en_atr"] < retroceso_max

    entries = vol_contenida & carry_intacto & retroceso_contenido
    entries = entries.fillna(False)

    carry_roto = df["close"] < ind["ma"]
    retroceso_roto = ind["retroceso_en_atr"] > (2.0 * retroceso_max)

    exits = carry_roto | retroceso_roto
    exits = exits.fillna(False)

    return entries, exits