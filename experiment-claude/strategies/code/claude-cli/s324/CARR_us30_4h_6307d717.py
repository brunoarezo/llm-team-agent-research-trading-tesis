import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_regimen": (100, 300, "int"),
    "atr_corto": (5, 20, "int"),
    "atr_largo": (30, 80, "int"),
    "ratio_contraccion": (0.55, 0.95, "float"),
    "ratio_salida": (1.0, 1.6, "float"),
}

HOLD_MAX = 40  # barras (constante interna, no es parámetro libre)


def _atr(df, periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, ma_regimen, atr_corto, atr_largo, ratio_contraccion, ratio_salida):
    sma_regimen = df["close"].rolling(ma_regimen, min_periods=ma_regimen).mean()
    atr_c = _atr(df, atr_corto)
    atr_l = _atr(df, atr_largo)
    ratio_atr = atr_c / atr_l

    out = pd.DataFrame(index=df.index)
    out["sma_regimen"] = sma_regimen
    out["atr_corto"] = atr_c
    out["atr_largo"] = atr_l
    out["ratio_atr"] = ratio_atr
    out["regimen_alcista"] = df["close"] > sma_regimen
    out["contraccion"] = ratio_atr < ratio_contraccion
    out["expansion"] = ratio_atr > ratio_salida
    return out


def generate_signals(df, ma_regimen, atr_corto, atr_largo, ratio_contraccion, ratio_salida):
    ind = indicators(df, ma_regimen, atr_corto, atr_largo, ratio_contraccion, ratio_salida)

    close_up = df["close"] > df["close"].shift(1)

    entries = (
        ind["regimen_alcista"]
        & ind["contraccion"]
        & close_up
    ).fillna(False)

    salida_vol = ind["expansion"].fillna(False)
    salida_regimen = (~ind["regimen_alcista"]).fillna(True)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    bars_in_trade = 0

    entries_arr = entries.to_numpy()
    salida_vol_arr = salida_vol.to_numpy()
    salida_regimen_arr = salida_regimen.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if salida_vol_arr[i] or salida_regimen_arr[i] or bars_in_trade >= HOLD_MAX:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
        if not in_position and entries_arr[i] and not exits_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits