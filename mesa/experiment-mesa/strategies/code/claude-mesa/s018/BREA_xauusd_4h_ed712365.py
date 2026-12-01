import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_chan": (60, 135, "int"),
    "tgt_atr": (1.0, 3.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, w_chan, tgt_atr, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # ATR20: media de (high-low) de las 20 barras que terminan en la barra ANTERIOR
    tr = high - low
    atr20 = tr.rolling(window=20, min_periods=20).mean().shift(1)

    # Techo: maximo de los high de las w_chan barras que terminan en la barra ANTERIOR
    techo = high.rolling(window=w_chan, min_periods=w_chan).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["techo"] = techo
    out["close"] = close
    out["is_midnight"] = df.index.hour == 0
    return out


def generate_signals(df, w_chan, tgt_atr, stop_atr):
    ind = indicators(df, w_chan, tgt_atr, stop_atr)
    close = df["close"].values
    techo = ind["techo"].values
    atr20 = ind["atr20"].values
    is_midnight = ind["is_midnight"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0
    max_hold = 18

    for t in range(n):
        if in_position:
            bars_in_trade += 1
            c = close[t]
            hit_target = (not np.isnan(entry_price)) and (c >= entry_price + tgt_atr * entry_atr)
            hit_stop = (not np.isnan(entry_price)) and (c <= entry_price - stop_atr * entry_atr)
            hit_time = bars_in_trade >= max_hold

            if hit_target or hit_stop or hit_time:
                if is_midnight[t]:
                    # posponer la salida a la siguiente barra: no se emite salida aqui,
                    # se mantiene el estado "debe salir" marcando bars_in_trade
                    # forzamos que en la proxima barra salga igualmente
                    bars_in_trade = max_hold  # asegura que siga cumpliendose hit_time
                    continue
                else:
                    exits[t] = True
                    in_position = False
                    entry_price = np.nan
                    entry_atr = np.nan
                    bars_in_trade = 0
                    continue

        if not in_position:
            if is_midnight[t]:
                continue
            if np.isnan(techo[t]) or np.isnan(atr20[t]):
                continue
            if close[t] > techo[t]:
                entries[t] = True
                in_position = True
                entry_price = close[t]
                entry_atr = atr20[t]
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s