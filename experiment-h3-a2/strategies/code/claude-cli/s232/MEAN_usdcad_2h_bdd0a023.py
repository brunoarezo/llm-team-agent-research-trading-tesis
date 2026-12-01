import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "z_band": (1.0, 3.0, "float"),
    "exhaust_n": (2, 15, "int"),
    "vol_cap": (1.2, 3.0, "float"),
    "max_hold": (5, 40, "int"),
}


def indicators(df, ma_n, z_band, exhaust_n, vol_cap, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n).mean()
    sd = close.rolling(ma_n).std()
    lower_band = ma - z_band * sd

    prev_close = close.shift(1)
    prev_lower_band = lower_band.shift(1)

    # Mínimo de las exhaust_n barras previas a la barra actual (sin incluirla)
    prior_low_min = low.shift(1).rolling(exhaust_n).min()

    # ATR(14)
    prev_close_atr = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_atr).abs(),
            (low - prev_close_atr).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()
    atr_avg100 = atr.rolling(100).mean()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sd"] = sd
    out["lower_band"] = lower_band
    out["prev_close"] = prev_close
    out["prev_lower_band"] = prev_lower_band
    out["prior_low_min"] = prior_low_min
    out["current_low"] = low
    out["atr"] = atr
    out["atr_avg100"] = atr_avg100
    return out


def generate_signals(df, ma_n, z_band, exhaust_n, vol_cap, max_hold):
    close = df["close"]
    low = df["low"]
    ind = indicators(df, ma_n, z_band, exhaust_n, vol_cap, max_hold)

    ma = ind["ma"]
    prev_close = ind["prev_close"]
    prev_lower_band = ind["prev_lower_band"]
    prior_low_min = ind["prior_low_min"]
    atr = ind["atr"]
    atr_avg100 = ind["atr_avg100"]

    # Condición 1: cierre anterior por debajo de la banda inferior
    cond_band = prev_close < prev_lower_band

    # Condición 2: agotamiento — el mínimo actual NO es inferior al mínimo
    # de las exhaust_n barras previas (el impulso bajista se ha detenido)
    cond_exhaust = low >= prior_low_min

    # Condición 3: filtro de volatilidad — ATR actual no supera vol_cap veces
    # su media de las últimas 100 barras
    cond_vol = atr <= vol_cap * atr_avg100

    entries = (cond_band & cond_exhaust & cond_vol).fillna(False)

    # Nivel de invalidación (mínimo de exhaust_n barras previas a la entrada)
    # se registra en el momento de la entrada y se mantiene fijo mientras
    # dura la posición mediante un forward-fill mecánico basado en el punto
    # de entrada.
    invalidation_level = prior_low_min.where(entries).ffill()

    exit_ma = close >= ma
    exit_invalidation = close < invalidation_level

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_ma_arr = exit_ma.to_numpy()
    exit_inv_arr = exit_invalidation.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            hit_ma = bool(exit_ma_arr[i])
            hit_time = bars_in_trade >= max_hold
            hit_inval = bool(exit_inv_arr[i])
            if hit_ma or hit_time or hit_inval:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits