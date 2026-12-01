import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 40, "int"),
    "umbral_compresion": (0.5, 0.95, "float"),
    "umbral_expansion": (1.1, 2.0, "float"),
    "n_vol": (10, 40, "int"),
    "hold_bars": (5, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_atr, umbral_compresion, umbral_expansion, n_vol, hold_bars):
    tr = _true_range(df)
    atr_media = tr.rolling(n_atr, min_periods=n_atr).mean()

    log_ret = np.log(df["close"] / df["close"].shift(1))
    vol_realizada = log_ret.rolling(n_vol, min_periods=n_vol).std()
    n_ref = max(n_vol * 2, 20)
    vol_mediana = vol_realizada.rolling(n_ref, min_periods=n_ref).median()

    umbral_compresion_nivel = atr_media * umbral_compresion
    umbral_expansion_nivel = atr_media * umbral_expansion

    contraccion = tr < umbral_compresion_nivel
    contraccion_doble = contraccion & contraccion.shift(1).fillna(False)

    vol_comprimida = vol_realizada < vol_mediana

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_media"] = atr_media
    out["umbral_compresion_nivel"] = umbral_compresion_nivel
    out["umbral_expansion_nivel"] = umbral_expansion_nivel
    out["vol_realizada"] = vol_realizada
    out["vol_mediana"] = vol_mediana
    out["contraccion_doble"] = contraccion_doble
    out["vol_comprimida"] = vol_comprimida
    return out


def generate_signals(df, n_atr, umbral_compresion, umbral_expansion, n_vol, hold_bars):
    ind = indicators(df, n_atr, umbral_compresion, umbral_expansion, n_vol, hold_bars)

    entries = ind["contraccion_doble"] & ind["vol_comprimida"]
    entries = entries.fillna(False)

    expansion = ind["true_range"] > ind["umbral_expansion_nivel"]
    expansion = expansion.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_desde_entrada = 0

    entries_arr = entries.to_numpy()
    expansion_arr = expansion.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_desde_entrada += 1
            if expansion_arr[i] or bars_desde_entrada >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_desde_entrada = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_desde_entrada = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits