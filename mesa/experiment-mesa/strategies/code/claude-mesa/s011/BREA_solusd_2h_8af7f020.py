import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_entry": (24, 120, "int"),
    "hold_max": (16, 90, "int"),
    "trail_atr": (1.5, 5.0, "float"),
    "atr_w": (10, 20, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, w_entry, hold_max, trail_atr, atr_w):
    high = df["high"]
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(window=atr_w, min_periods=atr_w).mean()

    # techo de varios dias: maximo de high sobre w_entry barras cerradas previas (sin incluir t)
    roof = high.shift(1).rolling(window=w_entry, min_periods=w_entry).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["roof"] = roof
    out["close"] = close
    out["breakout"] = close - roof
    return out


def generate_signals(df, w_entry, hold_max, trail_atr, atr_w):
    ind = indicators(df, w_entry, hold_max, trail_atr, atr_w)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    roof = ind["roof"].to_numpy()
    atr = ind["atr"].to_numpy()

    n = len(df)
    idx = df.index

    # Marca de barra no operable (00:00) si el indice tiene hora
    if hasattr(idx, "hour"):
        is_midnight = (idx.hour == 0)
    else:
        is_midnight = np.zeros(n, dtype=bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    atr_entrada = np.nan
    bars_since_entry = 0
    running_max_close = np.nan

    # condicion cruda de breakout (sin desplazar por regla de 00:00)
    raw_breakout = (~np.isnan(roof)) & (close > roof)

    i = 0
    while i < n:
        if not in_position:
            cond = raw_breakout[i]
            if cond:
                if is_midnight[i]:
                    # trasladar a la siguiente barra (02:00) solo si sigue siendo cierta alli
                    j = i + 1
                    if j < n and raw_breakout[j] and not np.isnan(atr[j - 1] if j - 1 >= 0 else np.nan):
                        entries[j] = True
                        entry_price = close[j]
                        atr_entrada = atr[j - 1] if j - 1 >= 0 else np.nan
                        if not np.isnan(atr_entrada):
                            in_position = True
                            bars_since_entry = 0
                            running_max_close = close[j]
                        i = j
                    else:
                        i += 1
                        continue
                else:
                    prev_atr = atr[i - 1] if i - 1 >= 0 else np.nan
                    if not np.isnan(prev_atr):
                        entries[i] = True
                        entry_price = close[i]
                        atr_entrada = prev_atr
                        in_position = True
                        bars_since_entry = 0
                        running_max_close = close[i]
            i += 1
            continue
        else:
            # en posicion: evaluar salida en esta barra (barras posteriores a la entrada)
            bars_since_entry += 1
            if close[i] > running_max_close:
                running_max_close = close[i]

            cond_a = close[i] <= (running_max_close - trail_atr * atr_entrada)
            cond_b = bars_since_entry >= hold_max
            has_new_high = running_max_close > entry_price
            cond_c = (not has_new_high) and (close[i] <= (entry_price - trail_atr * atr_entrada))

            exit_trigger = cond_a or cond_b or cond_c

            if exit_trigger:
                if is_midnight[i]:
                    j = i + 1
                    if j < n:
                        exits[j] = True
                    else:
                        exits[i] = True
                    in_position = False
                    atr_entrada = np.nan
                    entry_price = np.nan
                    running_max_close = np.nan
                    bars_since_entry = 0
                else:
                    exits[i] = True
                    in_position = False
                    atr_entrada = np.nan
                    entry_price = np.nan
                    running_max_close = np.nan
                    bars_since_entry = 0
            i += 1

    entries_s = pd.Series(entries, index=idx)
    exits_s = pd.Series(exits, index=idx)
    return entries_s, exits_s