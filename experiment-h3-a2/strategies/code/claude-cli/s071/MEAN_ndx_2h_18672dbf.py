import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_larga": (80, 250, "int"),
    "ma_corta": (10, 40, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr": (1.0, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, ma_larga, ma_corta, atr_n, k_atr, hold_max):
    sma_larga = df["close"].rolling(ma_larga, min_periods=ma_larga).mean()
    sma_corta = df["close"].rolling(ma_corta, min_periods=ma_corta).mean()
    atr = _atr(df, atr_n)
    umbral_retroceso = sma_corta - k_atr * atr
    rango_medio = (df["high"] + df["low"]) / 2.0
    tendencia_alcista = (df["close"] > sma_larga).astype(float)
    fuerza_barra = (
        (df["close"] > df["close"].shift(1)) | (df["close"] > rango_medio)
    ).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["sma_corta"] = sma_corta
    out["atr"] = atr
    out["umbral_retroceso"] = umbral_retroceso
    out["rango_medio"] = rango_medio
    out["tendencia_alcista"] = tendencia_alcista
    out["fuerza_barra"] = fuerza_barra
    return out


def generate_signals(df, ma_larga, ma_corta, atr_n, k_atr, hold_max):
    ind = indicators(df, ma_larga, ma_corta, atr_n, k_atr, hold_max)

    close = df["close"]
    tendencia_ok = close > ind["sma_larga"]
    retroceso_ok = close <= ind["umbral_retroceso"]
    barra_ok = (close > close.shift(1)) | (close > ind["rango_medio"])

    valid = ind["sma_larga"].notna() & ind["sma_corta"].notna() & ind["atr"].notna()

    entry_signal = tendencia_ok & retroceso_ok & barra_ok & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    close_vals = close.values
    sma_corta_vals = ind["sma_corta"].values
    atr_vals = ind["atr"].values
    entry_signal_vals = entry_signal.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            stop_hit = (not np.isnan(atr_vals[i])) and (
                close_vals[i] < entry_price - 2.0 * atr_vals[i]
            )
            back_above = (not np.isnan(sma_corta_vals[i])) and (
                close_vals[i] > sma_corta_vals[i]
            )
            time_hit = bars_in_trade >= hold_max

            if back_above or stop_hit or time_hit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits