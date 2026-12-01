import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (1, 6, "int"),
    "wide_mult": (1.0, 4.0, "float"),
    "trend_ma": (10, 100, "int"),
    "atr_n": (5, 30, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def _session_id(index):
    return index.normalize()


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
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, or_bars, wide_mult, trend_ma, atr_n, stop_atr):
    sess = _session_id(df.index)
    grp = df.groupby(sess)

    bar_num = grp.cumcount()
    is_or = bar_num < or_bars

    or_high_partial = df["high"].where(is_or)
    or_low_partial = df["low"].where(is_or)

    # Expanding max/min dentro de la sesión, solo con barras del rango de apertura,
    # y luego se propaga hacia adelante dentro de la misma sesión (usando solo
    # información ya conocida en el momento de cada barra).
    or_high_running = or_high_partial.groupby(sess).cummax()
    or_low_running = or_low_partial.groupby(sess).cummin()

    or_high = or_high_running.groupby(sess).ffill()
    or_low = or_low_running.groupby(sess).ffill()

    or_range = or_high - or_low

    atr = _atr(df, atr_n)
    ma = df["close"].rolling(trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["or_high"] = or_high
    out["or_low"] = or_low
    out["or_range"] = or_range
    out["atr"] = atr
    out["trend_ma_val"] = ma
    out["bar_num"] = bar_num
    out["is_or_bar"] = is_or
    return out


def generate_signals(df, or_bars, wide_mult, trend_ma, atr_n, stop_atr):
    sess = _session_id(df.index)
    ind = indicators(df, or_bars, wide_mult, trend_ma, atr_n, stop_atr)

    close = df["close"]
    or_high = ind["or_high"]
    or_low = ind["or_low"]
    or_range = ind["or_range"]
    atr = ind["atr"]
    ma = ind["trend_ma_val"]
    is_or_bar = ind["is_or_bar"]

    valid = (~is_or_bar) & or_high.notna() & or_low.notna() & atr.notna() & ma.notna()

    breakout_cond = (
        valid
        & (close > or_high)
        & (or_range < wide_mult * atr)
        & (close > ma)
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    or_low_arr = or_low.to_numpy()
    atr_arr = atr.to_numpy()
    breakout_arr = breakout_cond.to_numpy()
    sess_arr = sess.to_numpy()

    in_position = False
    entered_today = False
    entry_price = np.nan
    current_session = None

    for i in range(n):
        s = sess_arr[i]
        if s != current_session:
            # nueva sesión: cierra cualquier posición abierta al final de la sesión anterior
            if in_position:
                exits[i - 1] = True
                in_position = False
            current_session = s
            entered_today = False
            entry_price = np.nan

        if in_position:
            stop_hit = (
                (close_arr[i] < or_low_arr[i])
                or (close_arr[i] < entry_price - stop_atr * atr_arr[i])
            )
            if stop_hit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                continue

        if (not in_position) and (not entered_today) and breakout_arr[i]:
            entries[i] = True
            in_position = True
            entered_today = True
            entry_price = close_arr[i]

    # cierre forzoso al final de la última sesión si sigue abierta
    if in_position:
        exits[n - 1] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits