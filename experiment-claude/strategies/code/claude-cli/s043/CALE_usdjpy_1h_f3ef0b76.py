import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_in": (12, 20, "int"),
    "hora_out": (2, 10, "int"),
    "atr_n": (5, 30, "int"),
    "atr_mult": (1.2, 3.0, "float"),
    "tp_atr": (0.5, 3.0, "float"),
}


def indicators(df, hora_in, hora_out, atr_n, atr_mult, tp_atr):
    idx = df.index
    hour = idx.hour
    dow = idx.dayofweek  # viernes=4, lunes=0

    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_med = atr.rolling(200, min_periods=50).median()

    # retorno acumulado dentro del dia (viernes) desde apertura del dia hasta la barra actual
    day_key = idx.normalize()
    day_open = close.groupby(day_key).transform("first")
    day_open = df["open"].groupby(day_key).transform("first")
    intraday_ret = (close - day_open) / day_open

    out = pd.DataFrame(index=idx)
    out["hour"] = hour
    out["dow"] = dow
    out["atr"] = atr
    out["atr_med"] = atr_med
    out["intraday_ret"] = intraday_ret
    return out


def generate_signals(df, hora_in, hora_out, atr_n, atr_mult, tp_atr):
    ind = indicators(df, hora_in, hora_out, atr_n, atr_mult, tp_atr)

    hour = ind["hour"]
    dow = ind["dow"]
    atr = ind["atr"]
    atr_med = ind["atr_med"]
    intraday_ret = ind["intraday_ret"]
    close = df["close"]

    is_friday_entry_hour = (dow == 4) & (hour == hora_in)
    yen_bought = intraday_ret < 0
    calm_vol = atr <= (atr_mult * atr_med)

    entries = is_friday_entry_hour & yen_bought & calm_vol
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    atr_vals = atr.to_numpy()
    dow_vals = dow.to_numpy()
    hour_vals = hour.to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        entry_atr = atr_vals[i]
        if not np.isfinite(entry_atr):
            continue
        tp_level = entry_price + tp_atr * entry_atr

        j = i + 1
        exit_j = None
        while j < n:
            # condicion de tiempo: primera barra del lunes con hora >= hora_out
            if dow_vals[j] == 0 and hour_vals[j] >= hora_out:
                exit_j = j
                break
            # condicion de take-profit por ATR desde la entrada
            if close_vals[j] >= tp_level:
                exit_j = j
                break
            j += 1

        if exit_j is None:
            exit_j = n - 1

        exits.iloc[exit_j] = True

    return entries, exits