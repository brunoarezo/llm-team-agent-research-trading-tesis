import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_dn": (2, 6, "int"),
    "drop_atr": (0.0, 1.2, "float"),
    "atr_n": (8, 40, "int"),
    "hold_bars": (1, 6, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    # ATR usable en t se calcula hasta t-1 (no incluye la barra actual)
    return atr.shift(1)


def _broker_day(idx):
    # día de broker: cambia cuando hour==0 marca inicio de nuevo bloque de sesión;
    # usamos la fecha calendario del índice como proxy del día de broker
    return pd.Series(idx.date, index=idx)


def _prev_day_close(df):
    day = _broker_day(df.index)
    close = df["close"]
    # cierre de la última barra de cada día de broker
    last_close_per_day = close.groupby(day).transform("last")
    day_df = pd.DataFrame({"day": day.values, "last_close": last_close_per_day.values}, index=df.index)
    # mapear: para cada barra, el "cierre del día anterior completo" es el last_close
    # del día de broker inmediatamente anterior al día de la barra actual.
    unique_days = pd.Index(day.unique())
    day_to_close = {}
    sorted_days = sorted(unique_days)
    last_close_by_day = close.groupby(day).last()
    prev_close_map = {}
    for i, d in enumerate(sorted_days):
        if i == 0:
            prev_close_map[d] = np.nan
        else:
            prev_close_map[d] = last_close_by_day.loc[sorted_days[i - 1]]
    prev_day_close = day.map(prev_close_map)
    return prev_day_close


def indicators(df, n_dn, drop_atr, atr_n, hold_bars):
    close = df["close"]
    atr = _atr(df, atr_n)
    prev_day_close = _prev_day_close(df)

    down_move = close < close.shift(1)
    # racha de n_dn bajadas consecutivas hasta t inclusive
    streak = down_move.rolling(n_dn, min_periods=n_dn).apply(lambda x: 1.0 if x.all() else 0.0, raw=True)
    streak = streak.fillna(0).astype(bool)

    depth_threshold = prev_day_close - drop_atr * atr
    depth_ok = close <= depth_threshold

    hour = pd.Series(df.index.hour, index=df.index)
    hour_ok = hour.isin([16, 20])

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_day_close"] = prev_day_close
    out["depth_threshold"] = depth_threshold
    out["down_streak"] = streak.astype(float)
    out["hour_ok"] = hour_ok.astype(float)
    out["depth_ok"] = depth_ok.astype(float)
    return out


def generate_signals(df, n_dn, drop_atr, atr_n, hold_bars):
    close = df["close"]
    n = len(df)
    ind = indicators(df, n_dn, drop_atr, atr_n, hold_bars)

    hour = pd.Series(df.index.hour, index=df.index)
    hour_ok = hour.isin([16, 20])
    depth_ok = ind["depth_ok"].astype(bool)
    down_streak = ind["down_streak"].astype(bool)
    prev_day_close = ind["prev_day_close"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_signal = hour_ok & depth_ok & down_streak

    in_position = False
    entry_idx = -1
    bars_held = 0
    frozen_prev_day_close = np.nan
    pending_exit = False  # salida pendiente porque cayó en hour==0

    close_vals = close.values
    hour_vals = hour.values
    entry_sig_vals = entry_signal.values
    prev_day_close_vals = prev_day_close.values

    for t in range(n):
        h = hour_vals[t]
        is_tradeable = h != 0

        if in_position:
            if is_tradeable:
                bars_held += 1

            should_exit = False
            if pending_exit:
                should_exit = True
            else:
                if is_tradeable:
                    if bars_held >= hold_bars:
                        should_exit = True
                    elif close_vals[t] > frozen_prev_day_close:
                        should_exit = True

            if should_exit:
                if is_tradeable:
                    exits.iloc[t] = True
                    in_position = False
                    bars_held = 0
                    pending_exit = False
                else:
                    # barra hour==0: posponer el cierre a la siguiente barra operable
                    pending_exit = True

        if not in_position and not pending_exit:
            if entry_sig_vals[t] and is_tradeable and not np.isnan(prev_day_close_vals[t]):
                entries.iloc[t] = True
                in_position = True
                bars_held = 0
                frozen_prev_day_close = prev_day_close_vals[t]

    return entries, exits