import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "ret_thr": (0.1, 2.0, "float"),
    "hold_bars": (1, 10, "int"),
    "tp_atr": (0.5, 4.0, "float"),
}


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def _friday_ret_atr(df, atr_n):
    # Retorno de la sesion del viernes previo en unidades de ATR,
    # materializado y propagado (forward-fill) hacia adelante sin usar
    # informacion futura: solo se conoce una vez que la barra del viernes
    # ya cerro.
    close = df["close"]
    open_ = df["open"]
    atr = _atr(df, atr_n)

    is_friday = df.index.dayofweek == 4
    # retorno de cada barra (open->close de esa barra), valido solo en barras de viernes
    bar_ret = (close - open_) / atr.replace(0, np.nan)
    friday_bar_ret = bar_ret.where(is_friday)

    # último valor conocido de "retorno de barra de viernes" hasta el momento,
    # usando solo datos ya cerrados (shift(1) evita usar la propia barra actual)
    friday_ret_known = friday_bar_ret.ffill()
    friday_ret_atr = friday_ret_known.shift(1)
    return friday_ret_atr


def indicators(df, atr_n, ret_thr, hold_bars, tp_atr):
    atr = _atr(df, atr_n)
    friday_ret_atr = _friday_ret_atr(df, atr_n)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["friday_ret_atr"] = friday_ret_atr
    out["is_monday"] = (df.index.dayofweek == 0).astype(int)
    return out


def generate_signals(df, atr_n, ret_thr, hold_bars, tp_atr):
    ind = indicators(df, atr_n, ret_thr, hold_bars, tp_atr)
    atr = ind["atr"]
    friday_ret_atr = ind["friday_ret_atr"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dayofweek = df.index.dayofweek
    is_monday = dayofweek == 0
    # primera barra del lunes disponible: dayofweek==0 y la barra anterior
    # no es lunes (o es el inicio de la serie)
    prev_is_monday = pd.Series(is_monday, index=df.index).shift(1, fill_value=False)
    first_monday_bar = is_monday & (~prev_is_monday)

    condition = first_monday_bar & (friday_ret_atr < -ret_thr)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    close = df["close"].values
    atr_vals = atr.values
    cond_vals = condition.values

    for i in range(n):
        if not in_position:
            if cond_vals[i] and not np.isnan(atr_vals[i]) and atr_vals[i] > 0:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
        else:
            bars_held = i - entry_idx
            current_atr = atr_vals[entry_idx]
            take_profit_hit = (
                not np.isnan(current_atr)
                and (close[i] - entry_price) > tp_atr * current_atr
            )
            stop_hit = (
                not np.isnan(current_atr)
                and (close[i] - entry_price) < -2.5 * current_atr
            )
            time_hit = bars_held >= hold_bars

            if take_profit_hit or stop_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    return entries, exits