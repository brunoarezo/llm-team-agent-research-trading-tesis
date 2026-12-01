import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (12, 36, "int"),
    "hold_bars": (18, 54, "int"),
    "target_atr": (0.5, 3.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "dia_entrada": (0, 1, "int"),  # 0 = lunes, 1 = martes
}


def _atr(df, period=24):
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
    return tr.rolling(window=period, min_periods=period).mean()


def indicators(df, lookback, hold_bars, target_atr, stop_atr, dia_entrada):
    close = df["close"]

    # Retorno de las ultimas `lookback` barras cerradas (sin incluir la actual)
    ret_lookback = close.shift(1) / close.shift(1 + lookback) - 1.0

    atr = _atr(df, period=24)

    dow = df.index.dayofweek  # 0=lunes ... 6=domingo
    dow = pd.Series(dow, index=df.index)

    # primera barra del dia: dia distinto al dia de la barra previa
    day_id = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(df.index.date, index=df.index)
    day_id = pd.Series(day_id, index=df.index)
    is_first_bar_of_day = day_id != day_id.shift(1)
    is_first_bar_of_day.iloc[0] = False

    dia_objetivo = 0 if dia_entrada == 0 else 1
    es_dia_objetivo = dow == dia_objetivo

    out = pd.DataFrame(index=df.index)
    out["ret_lookback"] = ret_lookback
    out["atr"] = atr
    out["dow"] = dow
    out["is_first_bar_of_day"] = is_first_bar_of_day
    out["es_dia_objetivo"] = es_dia_objetivo
    return out


def generate_signals(df, lookback, hold_bars, target_atr, stop_atr, dia_entrada):
    ind = indicators(df, lookback, hold_bars, target_atr, stop_atr, dia_entrada)
    close = df["close"]
    n = len(df)

    cond_entrada = (
        ind["is_first_bar_of_day"]
        & ind["es_dia_objetivo"]
        & (ind["ret_lookback"] < 0.0)
        & ind["ret_lookback"].notna()
        & ind["atr"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    atr_vals = ind["atr"].to_numpy()
    cond_vals = cond_entrada.to_numpy()

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if cond_vals[i]:
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                entries.iat[i] = True
        else:
            bars_held = i - entry_idx
            cum_ret = close_vals[i] / entry_price - 1.0

            hit_target = (
                not np.isnan(entry_atr)
                and entry_atr > 0
                and cum_ret >= target_atr * (entry_atr / entry_price)
            )
            hit_stop = (
                not np.isnan(entry_atr)
                and entry_atr > 0
                and cum_ret <= -stop_atr * (entry_atr / entry_price)
            )
            time_exit = bars_held >= hold_bars

            if hit_target or hit_stop or time_exit:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan

    return entries, exits