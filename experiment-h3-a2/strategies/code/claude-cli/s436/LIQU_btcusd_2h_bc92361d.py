import numpy as np
import pandas as pd

# Parámetros fijos del contrato de la idea (no se exponen como libres porque
# el límite es de 5 parámetros optimizables; se fijan en los valores por
# defecto sugeridos en la idea).
WIN_START = 22      # hora UTC de inicio de ventana (22:00)
WIN_END = 6          # hora UTC de fin de ventana (06:00), cruza medianoche
DROP_BARS = 4        # barras de 2h usadas para medir la caída acumulada
TP_ATR = 1.0         # take-profit en múltiplos de ATR (valor sugerido medio)
MAX_HOLD = 12        # tope duro de barras en posición

PARAM_SPACE = {
    "drop_atr": (1.0, 3.0, "float"),
    "atr_len": (20, 80, "int"),
    "close_loc_max": (0.2, 0.5, "float"),
    "exit_hour": (8, 16, "int"),
    "stop_atr": (2.0, 4.0, "float"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, drop_atr, atr_len, close_loc_max, exit_hour, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr = _atr(df, atr_len)

    # Caída acumulada en las últimas DROP_BARS barras (usa solo pasado).
    drop_ret = close.pct_change(DROP_BARS)

    # Umbral de caída medido en ATR relativo al precio.
    drop_threshold = -drop_atr * atr / close

    # Ubicación del cierre dentro del rango de la barra (0 = en el low).
    rng = (high - low)
    close_loc = pd.Series(
        np.where(rng > 0, (close - low) / rng.replace(0, np.nan), 0.5),
        index=df.index,
    )
    close_loc = close_loc.fillna(0.5)

    hour = pd.Series(df.index.hour, index=df.index)
    in_window = (hour >= WIN_START) | (hour < WIN_END)

    return pd.DataFrame(
        {
            "atr": atr,
            "drop_ret": drop_ret,
            "drop_threshold": drop_threshold,
            "close_loc": close_loc,
            "hour": hour,
            "in_window": in_window.astype(float),
        },
        index=df.index,
    )


def generate_signals(df, drop_atr, atr_len, close_loc_max, exit_hour, stop_atr):
    ind = indicators(df, drop_atr, atr_len, close_loc_max, exit_hour, stop_atr)

    close = df["close"].values
    atr = ind["atr"].values
    drop_ret = ind["drop_ret"].values
    drop_threshold = ind["drop_threshold"].values
    close_loc = ind["close_loc"].values
    hour = ind["hour"].values
    in_window = ind["in_window"].values.astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    min_start = max(atr_len, DROP_BARS)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if i < min_start:
            continue

        if not in_position:
            if not in_window[i]:
                continue
            if np.isnan(atr[i]) or np.isnan(drop_ret[i]):
                continue
            cond_drop = drop_ret[i] <= drop_threshold[i]
            cond_loc = close_loc[i] <= close_loc_max
            if cond_drop and cond_loc:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr[i]
                bars_held = 0
        else:
            bars_held += 1
            price = close[i]

            cond_clock = hour[i] >= exit_hour
            cond_tp = price >= entry_price + TP_ATR * entry_atr
            cond_sl = price <= entry_price - stop_atr * entry_atr
            cond_maxhold = bars_held >= MAX_HOLD

            if cond_clock or cond_tp or cond_sl or cond_maxhold:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits