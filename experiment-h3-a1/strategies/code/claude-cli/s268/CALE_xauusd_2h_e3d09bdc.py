import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_debilidad": (0.003, 0.03, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 20, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)  # dato pasado, no futuro
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _calendar_features(df):
    idx = df.index
    weekday = pd.Series(idx.dayofweek, index=idx)  # 0=lunes ... 4=viernes
    date = pd.Series(idx.date, index=idx)
    prev_date = date.shift(1)  # comparación solo con la barra anterior
    is_new_day = date != prev_date

    is_friday = weekday == 4
    is_monday = weekday == 0

    is_friday_first_bar = is_friday & is_new_day
    is_monday_first_bar = is_monday & is_new_day

    # Se registra el open/close solo en las barras de viernes correspondientes
    # y se propaga hacia adelante (ffill): esto solo usa información ya
    # materializada (barras pasadas o la barra actual), nunca futura.
    friday_open_raw = df["open"].where(is_friday_first_bar)
    friday_close_raw = df["close"].where(is_friday)

    friday_open_filled = friday_open_raw.ffill()
    friday_close_filled = friday_close_raw.ffill()

    return is_monday_first_bar, friday_open_filled, friday_close_filled


def indicators(df, umbral_debilidad, atr_n, hold_bars, stop_atr):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median_250 = atr.rolling(250, min_periods=250).median()

    is_monday_first_bar, friday_open_filled, friday_close_filled = _calendar_features(df)

    friday_return = friday_close_filled / friday_open_filled - 1.0

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_median_250"] = atr_median_250
    out["friday_open"] = friday_open_filled
    out["friday_close"] = friday_close_filled
    out["friday_return"] = friday_return
    out["is_monday_first_bar"] = is_monday_first_bar.astype(float)
    return out


def generate_signals(df, umbral_debilidad, atr_n, hold_bars, stop_atr):
    ind = indicators(df, umbral_debilidad, atr_n, hold_bars, stop_atr)

    weakness = ind["friday_return"] < -umbral_debilidad
    vol_filter = ind["atr"] > ind["atr_median_250"]
    is_monday_first_bar = ind["is_monday_first_bar"] > 0.5

    entries_raw = (is_monday_first_bar & weakness & vol_filter).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low = df["low"].values
    atr_vals = ind["atr"].values
    entries_vals = entries_raw.values

    in_position = False
    entry_i = -1
    entry_low = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                cur_atr = atr_vals[i]
                if not np.isnan(cur_atr):
                    in_position = True
                    entry_i = i
                    entry_low = low[i]
                    entry_atr = cur_atr
                    entries.iloc[i] = True
        else:
            bars_held = i - entry_i
            stop_level = entry_low - stop_atr * entry_atr
            hit_stop = low[i] < stop_level
            time_exit = bars_held >= hold_bars
            if hit_stop or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                entry_low = np.nan
                entry_atr = np.nan

    return entries, exits