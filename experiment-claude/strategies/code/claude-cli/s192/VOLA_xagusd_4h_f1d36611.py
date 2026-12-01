import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 8, "int"),
    "mult_vol": (1.2, 3.5, "float"),
    "n": (10, 40, "int"),
    "umbral_ret": (0.3, 2.5, "float"),
    "hold_max": (5, 30, "int"),
}


def indicators(df, k, mult_vol, n, umbral_ret, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Racha de barras consecutivas bajistas terminando en la barra actual
    bearish = (close < open_).astype(int)
    change = bearish.ne(bearish.shift(1).fillna(bearish.iloc[0] if len(bearish) else 0))
    group_id = change.cumsum()
    consec = bearish.groupby(group_id).cumcount() + 1
    consec_bearish = consec.where(bearish == 1, 0)

    # ATR de n barras (usa solo la barra actual y anteriores)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n, min_periods=n).mean()

    # Mediana de volumen de las n barras previas (excluye la barra actual)
    vol_median = volume.shift(1).rolling(n, min_periods=n).median()
    vol_ratio = volume / vol_median

    # Retorno acumulado (en precio) de las ultimas k barras cerradas
    ret_acum = close - close.shift(k)

    # Media movil simple de k*2 barras, usada como referencia de salida
    sma_exit = close.rolling(k * 2, min_periods=k * 2).mean()

    out = pd.DataFrame(index=df.index)
    out["consec_bearish"] = consec_bearish
    out["atr"] = atr
    out["vol_ratio"] = vol_ratio
    out["ret_acum"] = ret_acum
    out["sma_exit"] = sma_exit
    return out


def generate_signals(df, k, mult_vol, n, umbral_ret, hold_max):
    ind = indicators(df, k, mult_vol, n, umbral_ret, hold_max)

    cond_precio = ind["consec_bearish"] >= k
    cond_actividad = ind["vol_ratio"] > mult_vol
    cond_agotamiento = ind["ret_acum"] < (-umbral_ret * ind["atr"])

    raw_entry = (cond_precio & cond_actividad & cond_agotamiento).fillna(False)

    close = df["close"]
    sma_exit = ind["sma_exit"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    for i in range(len(df)):
        if in_position:
            bars_in_position += 1
            sma_val = sma_exit.iloc[i]
            cond_sma = bool(close.iloc[i] > sma_val) if pd.notna(sma_val) else False
            cond_hold = bars_in_position >= hold_max
            if cond_sma or cond_hold:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if bool(raw_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits