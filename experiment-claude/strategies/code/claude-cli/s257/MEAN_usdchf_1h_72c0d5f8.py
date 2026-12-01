import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (8, 40, "int"),
    "lookback": (5, 40, "int"),
    "k_desp": (0.5, 3.0, "float"),
    "k_vol": (1.0, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, lookback, k_desp, k_vol, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    sma_center = close.rolling(atr_n, min_periods=atr_n).mean()

    # mínimo local de cierres de las `lookback` barras anteriores (sin incluir la actual)
    rolling_min_close = close.shift(1).rolling(lookback, min_periods=lookback).min()

    desplazamiento = (close - open_) / atr

    vol_mediana = volume.rolling(atr_n, min_periods=atr_n).median()
    vol_ratio = volume / vol_mediana

    nuevo_minimo = (close < rolling_min_close).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["sma_center"] = sma_center
    out["rolling_min_close"] = rolling_min_close
    out["desplazamiento"] = desplazamiento
    out["vol_ratio"] = vol_ratio
    out["nuevo_minimo"] = nuevo_minimo
    return out


def generate_signals(df, atr_n, lookback, k_desp, k_vol, hold_max):
    ind = indicators(df, atr_n, lookback, k_desp, k_vol, hold_max)

    close = df["close"]

    # Condiciones evaluadas sobre la barra PREVIA ya cerrada, la entrada se
    # ejecuta en la barra actual (que abre después de conocer esos datos).
    cond_min_local = ind["nuevo_minimo"].shift(1).fillna(0).astype(bool)
    cond_desplazamiento = (ind["desplazamiento"].shift(1) < -k_desp).fillna(False)
    cond_volumen = (ind["vol_ratio"].shift(1) > k_vol).fillna(False)

    entries = cond_min_local & cond_desplazamiento & cond_volumen

    # Evitar señales antes de tener suficiente historia
    valid = ind["atr"].shift(1).notna() & ind["rolling_min_close"].shift(1).notna()
    entries = entries & valid

    # Salida: cierre supera la media móvil central (retorno al rango) o
    # transcurren hold_max barras desde la entrada.
    sma_center = ind["sma_center"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_arr = entries.values
    close_arr = close.values
    sma_arr = sma_center.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_by_center = (
                not np.isnan(sma_arr[i]) and close_arr[i] > sma_arr[i]
            )
            exit_by_time = bars_in_trade >= hold_max
            if exit_by_center or exit_by_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    return entries, exits