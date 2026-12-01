import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_day": (0, 4, "int"),        # 0=lunes ... 4=viernes
    "prev_ret_max": (-0.02, 0.02, "float"),   # techo del retorno del dia anterior completo
    "hold_bars": (1, 12, "int"),       # barras de 4h en posicion (hasta 2 dias)
    "take_mult": (0.5, 4.0, "float"),  # multiplo de ATR para take profit anticipado
    "atr_period": (5, 30, "int"),      # periodo del ATR
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _prev_day_return(df):
    # Retorno close-a-close del dia anterior completo, mapeado a cada barra
    # del dia siguiente. Solo usa cierres ya cerrados -> sin fuga de futuro.
    date_norm = df.index.normalize()
    daily_close = df.groupby(date_norm)["close"].last()
    daily_ret = daily_close.pct_change()
    prev_day_ret_daily = daily_ret.shift(1)
    date_series = pd.Series(date_norm, index=df.index)
    return date_series.map(prev_day_ret_daily)


def _first_bar_of_day(df):
    date_norm = df.index.normalize()
    date_series = pd.Series(date_norm, index=df.index)
    return (date_series != date_series.shift(1))


def indicators(df, entry_day, prev_ret_max, hold_bars, take_mult, atr_period):
    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_ref = atr.shift(1)  # ATR calculado en la barra previa a la entrada

    prev_day_ret = _prev_day_return(df)
    is_first_bar = _first_bar_of_day(df).astype(int)
    day_of_week = pd.Series(df.index.dayofweek, index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_ref": atr_ref,
            "prev_day_ret": prev_day_ret,
            "is_first_bar_of_day": is_first_bar,
            "day_of_week": day_of_week,
        },
        index=df.index,
    )
    return out


def generate_signals(df, entry_day, prev_ret_max, hold_bars, take_mult, atr_period):
    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_ref = atr.shift(1)

    prev_day_ret = _prev_day_return(df)
    is_first_bar = _first_bar_of_day(df)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    entry_condition = (
        is_first_bar
        & (dow == entry_day)
        & (prev_day_ret < prev_ret_max)
    ).fillna(False).astype(bool)

    n = len(df)
    close = df["close"].values
    open_ = df["open"].values
    entry_cond_arr = entry_condition.values
    atr_ref_arr = atr_ref.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            if entry_price != 0 and not np.isnan(entry_price):
                cur_ret = (close[t] - entry_price) / entry_price
            else:
                cur_ret = 0.0

            hit_take = False
            if (not np.isnan(entry_atr)) and entry_price not in (0, np.nan):
                take_profit_level = (take_mult * entry_atr) / entry_price
                hit_take = cur_ret >= take_profit_level

            hit_hold = bars_held >= hold_bars

            if hit_take or hit_hold:
                exits[t] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
                continue

        if (not in_position) and entry_cond_arr[t]:
            entries[t] = True
            in_position = True
            entry_idx = t
            entry_price = open_[t]
            entry_atr = atr_ref_arr[t]

    if in_position and n > 0:
        exits[n - 1] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s