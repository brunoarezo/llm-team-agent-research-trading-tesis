import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lento": (80, 260, "int"),
    "n_rapido": (10, 50, "int"),
    "m_rango": (10, 60, "int"),
    "n_atr": (7, 30, "int"),
    "k_atr": (1.0, 4.0, "float"),
}


def indicators(df, n_lento, n_rapido, m_rango, n_atr, k_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_lenta = close.rolling(n_lento).mean()
    sma_rapida = close.rolling(n_rapido).mean()

    roll_high = high.rolling(m_rango).max()
    roll_low = low.rolling(m_rango).min()
    rango = roll_high - roll_low
    posicion_rango = (close - roll_low) / rango.replace(0, np.nan)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    tendencia_carry = close > sma_lenta
    retroceso_sma = close < sma_rapida
    retroceso_cuartil = posicion_rango < 0.25
    giro_alcista = close > df["open"]

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["sma_rapida"] = sma_rapida
    out["roll_high"] = roll_high
    out["roll_low"] = roll_low
    out["posicion_rango"] = posicion_rango
    out["atr"] = atr
    out["tendencia_carry"] = tendencia_carry
    out["retroceso_sma"] = retroceso_sma
    out["retroceso_cuartil"] = retroceso_cuartil
    out["giro_alcista"] = giro_alcista

    return out


def generate_signals(df, n_lento, n_rapido, m_rango, n_atr, k_atr):
    ind = indicators(df, n_lento, n_rapido, m_rango, n_atr, k_atr)
    close = df["close"]

    retroceso = ind["retroceso_sma"] | ind["retroceso_cuartil"]
    entries = ind["tendencia_carry"] & retroceso & ind["giro_alcista"]
    entries = entries.fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    roll_high_arr = ind["roll_high"].to_numpy()
    atr_arr = ind["atr"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    hold_max = m_rango * 2

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            target = roll_high_arr[i]
            stop_level = entry_price - k_atr * atr_arr[i] if not np.isnan(atr_arr[i]) else np.nan

            hit_target = (not np.isnan(target)) and close_arr[i] > target
            hit_stop = (not np.isnan(stop_level)) and close_arr[i] < stop_level
            hit_time = bars_in_trade >= hold_max

            if hit_target or hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
        else:
            if entries_arr[i]:
                in_position = True
                entry_price = close_arr[i]
                bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits