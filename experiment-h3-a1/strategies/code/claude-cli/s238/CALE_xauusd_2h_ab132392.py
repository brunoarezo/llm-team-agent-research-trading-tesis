import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 14, "int"),
    "ret_max": (-0.03, 0.03, "float"),
    "hold_bars": (1, 20, "int"),
    "k": (0.3, 5.0, "float"),
}


def indicators(df, hora_entrada, ret_max, hold_bars, k):
    idx = df.index
    dow = idx.dayofweek  # Monday=0 ... Sunday=6

    is_friday = pd.Series(dow == 4, index=idx)
    is_thursday = pd.Series(dow == 3, index=idx)

    # Cierre de la ultima barra del viernes / jueves, propagado
    # SOLO hacia adelante (ffill es causal: en cada fila usa unicamente
    # valores de esa fila o anteriores, nunca futuros).
    friday_close_raw = df["close"].where(is_friday)
    thursday_close_raw = df["close"].where(is_thursday)

    last_friday_close = friday_close_raw.ffill()
    last_thursday_close = thursday_close_raw.ffill()

    friday_ret = last_friday_close / last_thursday_close - 1.0

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=24, min_periods=24).mean()

    out = pd.DataFrame(
        {
            "friday_ret": friday_ret,
            "atr": atr,
            "hour": pd.Series(idx.hour, index=idx).astype(float),
            "dayofweek": pd.Series(dow, index=idx).astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_entrada, ret_max, hold_bars, k):
    ind = indicators(df, hora_entrada, ret_max, hold_bars, k)

    is_monday = ind["dayofweek"] == 0
    hour_ok = ind["hour"] >= hora_entrada
    ret_ok = ind["friday_ret"] < ret_max

    cond = (is_monday & hour_ok & ret_ok & ind["friday_ret"].notna() & ind["atr"].notna())
    cond = cond.fillna(False)

    # Solo la primera barra del lunes que cumple la condicion, por semana.
    # El cumsum agrupado por semana es causal: en la fila t solo usa
    # informacion de esa fila y de filas anteriores de la misma semana.
    week_id = df.index.to_period("W")
    cond_rank = cond.groupby(week_id).cumsum()
    first_in_week = cond & (cond_rank == 1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    trigger = first_in_week.to_numpy()

    in_position = False
    bars_held = 0
    target = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            reached_target = (not np.isnan(target)) and (high[i] >= target)
            time_exit = bars_held >= hold_bars
            if reached_target or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                target = np.nan
            continue

        if trigger[i]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            entry_price = close[i]
            a = atr_vals[i]
            target = entry_price + k * a if not np.isnan(a) else np.nan

    return entries, exits