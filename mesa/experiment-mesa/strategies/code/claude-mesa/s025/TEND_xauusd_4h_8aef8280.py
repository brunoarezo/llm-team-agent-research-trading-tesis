import pandas as pd
import numpy as np

PARAM_SPACE = {
    "j": (1, 3, "int"),
    "buf_atr": (0.0, 0.2, "float"),
    "k": (12, 24, "int"),
    "hold_bars": (6, 24, "int"),
}


def _daily_stats(df):
    day = df.index.normalize()
    close_d_map = df.groupby(day)["close"].last()
    high_d_map = df.groupby(day)["high"].max()
    low_d_map = df.groupby(day)["low"].min()
    return day, close_d_map, high_d_map, low_d_map


def _atr(df, n=24):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, j, buf_atr, k, hold_bars):
    day, close_d_map, high_d_map, low_d_map = _daily_stats(df)
    unique_days = close_d_map.index

    # Para cada barra t, el "dia de broker completo anterior" D1 es el ultimo
    # dia distinto de day[t] que ya cerro antes de t.
    day_pos = pd.Series(np.arange(len(unique_days)), index=unique_days)
    # posicion del dia actual de cada barra dentro de la lista de dias unicos
    cur_day_idx = day.map(day_pos)

    n = len(df)
    close_d1 = np.full(n, np.nan)
    high_d1 = np.full(n, np.nan)
    low_d1 = np.full(n, np.nan)
    ladder_ok = np.zeros(n, dtype=bool)

    close_d_vals = close_d_map.values
    high_d_vals = high_d_map.values
    low_d_vals = low_d_map.values
    n_days = len(unique_days)

    cur_day_idx_vals = cur_day_idx.values.astype(float)

    for idx in range(n):
        cdi = cur_day_idx_vals[idx]
        if np.isnan(cdi):
            continue
        cdi = int(cdi)
        d1_idx = cdi - 1
        if d1_idx < 0:
            continue
        close_d1[idx] = close_d_vals[d1_idx]
        high_d1[idx] = high_d_vals[d1_idx]
        low_d1[idx] = low_d_vals[d1_idx]

        # Escalera: close_d(D_i) > close_d(D_{i+1}) para i=1..j
        # D1=d1_idx, D2=d1_idx-1, ..., D(j+1)=d1_idx-j
        if d1_idx - j < 0:
            continue
        ok = True
        for i in range(j):
            d_i_idx = d1_idx - i
            d_ip1_idx = d1_idx - i - 1
            if not (close_d_vals[d_i_idx] > close_d_vals[d_ip1_idx]):
                ok = False
                break
        ladder_ok[idx] = ok

    atr = _atr(df, 24)

    out = pd.DataFrame(index=df.index)
    out["close_d1"] = close_d1
    out["high_d1"] = high_d1
    out["low_d1"] = low_d1
    out["atr"] = atr
    out["ladder_ok"] = ladder_ok
    out["step_level"] = out["high_d1"] + buf_atr * out["atr"]
    out["step_building"] = df["close"] > out["step_level"]
    out["regime_ref"] = df["close"].shift(k)
    out["regime_ok"] = df["close"] > out["regime_ref"]
    out["hour"] = df.index.hour
    return out


def generate_signals(df, j, buf_atr, k, hold_bars):
    ind = indicators(df, j, buf_atr, k, hold_bars)
    n = len(df)
    hour = ind["hour"].values
    ladder_ok = ind["ladder_ok"].values
    step_building = ind["step_building"].values
    regime_ok = ind["regime_ok"].values
    low_d1 = ind["low_d1"].values
    close = df["close"].values

    allowed_hours = {12, 16, 20}

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_low_d1 = np.nan
    bars_held = 0

    for t in range(n):
        h = hour[t]
        if in_position:
            operable = (h != 0)
            # Condicion de tiempo: hold_bars barras operables desde la entrada
            cond_time = operable and (bars_held >= hold_bars)
            cond_price = (not np.isnan(entry_low_d1)) and (close[t] < entry_low_d1)
            should_exit = cond_time or cond_price

            if operable:
                if should_exit:
                    exits[t] = True
                    in_position = False
                    entry_low_d1 = np.nan
                    bars_held = 0
                else:
                    bars_held += 1
            # si h==0, nunca se cierra aqui (regla de medianoche); el contador
            # de hold_bars no avanza en barras no operables
            continue

        # No hay posicion abierta: evaluar entrada
        if h in allowed_hours:
            cond1 = True
            cond2 = ladder_ok[t]
            cond3 = step_building[t]
            cond4 = regime_ok[t]
            if cond1 and cond2 and cond3 and cond4 and not np.isnan(low_d1[t]):
                entries[t] = True
                in_position = True
                entry_low_d1 = low_d1[t]
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits