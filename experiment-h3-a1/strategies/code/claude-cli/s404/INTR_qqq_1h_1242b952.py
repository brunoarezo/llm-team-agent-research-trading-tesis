import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_dia": (0.001, 0.015, "float"),
    "min_barras_dia": (2, 5, "int"),
    "ventana_atr": (10, 80, "int"),
    "objetivo_atr": (0.3, 1.5, "float"),
}


def _day_context(df):
    day = df.index.normalize()
    day_open = df["open"].groupby(day).transform("first")
    running_low = df.groupby(day)["low"].cummin()
    running_ret = df["close"] / day_open - 1.0
    bar_count = df.groupby(day).cumcount() + 1
    is_last_of_day = day != day.to_series(index=df.index).shift(-1).reindex(df.index)
    return running_low, running_ret, bar_count, day, is_last_of_day


def indicators(df, caida_dia, min_barras_dia, ventana_atr, objetivo_atr):
    day = df.index.normalize()
    day_open = df["open"].groupby(day).transform("first")
    running_low = df.groupby(day)["low"].cummin()
    running_ret = df["close"] / day_open - 1.0
    bar_count = (df.groupby(day).cumcount() + 1).astype(float)

    prev_running_low = running_low.shift(1)
    prev_close = df["close"].shift(1)
    prev_low = df["low"].shift(1)

    # barra t-1 marco el minimo del dia hasta ese punto
    prev_marked_low = (prev_low <= prev_running_low) & (bar_count.shift(1) >= 1)

    higher_low = df["low"] > prev_low
    higher_close = df["close"] > prev_close

    prev_tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = prev_tr.rolling(ventana_atr, min_periods=ventana_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["running_low"] = running_low
    out["running_ret"] = running_ret
    out["bar_count"] = bar_count
    out["prev_marked_low"] = prev_marked_low.astype(float)
    out["higher_low"] = higher_low.astype(float)
    out["higher_close"] = higher_close.astype(float)
    out["atr"] = atr
    out["caida_dia_thresh"] = -float(caida_dia)
    out["min_barras_dia_thresh"] = float(min_barras_dia)
    return out


def generate_signals(df, caida_dia, min_barras_dia, ventana_atr, objetivo_atr):
    ind = indicators(df, caida_dia, min_barras_dia, ventana_atr, objetivo_atr)
    day = df.index.normalize()

    prev_low = df["low"].shift(1)
    prev_marked_low = ind["prev_marked_low"] > 0.5
    higher_low = ind["higher_low"] > 0.5
    higher_close = ind["higher_close"] > 0.5
    day_in_loss = ind["running_ret"] < -float(caida_dia)
    enough_bars = ind["bar_count"] >= float(min_barras_dia)

    signal_bar = (
        prev_marked_low
        & higher_low
        & higher_close
        & day_in_loss
        & enough_bars
        & prev_low.notna()
    )

    # entrada en la apertura de la barra siguiente a la senal
    entries = signal_bar.shift(1).fillna(False).astype(bool)
    # evitar entrar si ya cambio de dia (no tiene sentido entrar al dia siguiente
    # por una senal del dia anterior)
    same_day_as_signal = day == day.to_series(index=df.index).shift(1)
    entries = entries & same_day_as_signal.fillna(False)

    n = len(df)
    is_last_bar_of_day = pd.Series(False, index=df.index)
    if n > 0:
        next_day = day.to_series(index=df.index).shift(-1)
        is_last_bar_of_day = (day != next_day).fillna(True)

    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    atr_at_entry = np.nan
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)
    high_arr = df["high"].to_numpy()
    open_arr = df["open"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    last_day_arr = is_last_bar_of_day.to_numpy()
    objetivo = float(objetivo_atr)

    for i in range(n):
        if in_position:
            target_hit = (
                not np.isnan(atr_at_entry)
                and high_arr[i] >= entry_price + objetivo * atr_at_entry
            )
            if target_hit or last_day_arr[i]:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                atr_at_entry = np.nan

        if not in_position and entries_arr[i]:
            in_position = True
            entry_price = open_arr[i]
            atr_at_entry = atr_arr[i - 1] if i > 0 else np.nan

    exits = pd.Series(exits_arr, index=df.index)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits