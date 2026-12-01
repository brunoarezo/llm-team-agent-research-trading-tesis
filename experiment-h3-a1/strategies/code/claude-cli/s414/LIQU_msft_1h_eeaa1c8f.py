import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_atr_mult": (0.1, 1.0, "float"),
    "atr_len": (5, 40, "int"),
    "hold_bars": (1, 8, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _day_markers(df):
    day = df.index.normalize()
    is_first_bar = day != pd.Series(day, index=df.index).shift(1)
    is_first_bar.iloc[0] = True
    return day, is_first_bar.fillna(True)


def indicators(df, gap_atr_mult, atr_len, hold_bars):
    close = df["close"]
    open_ = df["open"]

    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    day, is_first_bar = _day_markers(df)

    # close previo al dia (close de la ultima barra del dia anterior),
    # propagado hacia adelante solo con datos ya conocidos (ffill, no bfill)
    prev_day_close_at_first_bar = close.shift(1).where(is_first_bar)
    prev_day_close = prev_day_close_at_first_bar.ffill()

    # ATR previo al dia (ultimo ATR calculado el dia anterior)
    prev_atr_at_first_bar = atr.shift(1).where(is_first_bar)
    prev_atr = prev_atr_at_first_bar.ffill()

    gap = (open_ / prev_day_close) - 1.0
    gap_threshold = -gap_atr_mult * (prev_atr / prev_day_close)

    bar_bullish = close > open_
    gap_not_closed = close < prev_day_close

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_day_close"] = prev_day_close
    out["gap"] = gap
    out["gap_threshold"] = gap_threshold
    out["is_first_bar"] = is_first_bar.astype(float)
    out["bar_bullish"] = bar_bullish.astype(float)
    out["gap_not_closed"] = gap_not_closed.astype(float)
    out["day"] = day.astype("int64")
    return out


def generate_signals(df, gap_atr_mult, atr_len, hold_bars):
    ind = indicators(df, gap_atr_mult, atr_len, hold_bars)
    close = df["close"]

    is_first_bar = ind["is_first_bar"] > 0.5
    valid_gap = ind["gap"] < ind["gap_threshold"]
    bar_bullish = ind["bar_bullish"] > 0.5
    gap_not_closed = ind["gap_not_closed"] > 0.5

    entries = is_first_bar & valid_gap & bar_bullish & gap_not_closed
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    day_vals = ind["day"].values
    close_vals = close.values
    prev_day_close_vals = ind["prev_day_close"].values
    entry_idx = np.where(entries.values)[0]

    for idx in entry_idx:
        entry_day = day_vals[idx]
        target_close = prev_day_close_vals[idx]
        exit_i = None
        bars_held = 0
        for j in range(idx + 1, n):
            same_day = day_vals[j] == entry_day
            bars_held += 1
            # (a) recupera el close del dia previo (hueco cerrado)
            if not np.isnan(target_close) and close_vals[j] >= target_close:
                exit_i = j
                break
            # (b) han transcurrido hold_bars barras desde la entrada
            if bars_held >= hold_bars:
                exit_i = j
                break
            # (c) cierre de la sesion regular del mismo dia (ultima barra del dia)
            is_last_of_day = (j == n - 1) or (day_vals[j + 1] != entry_day)
            if same_day and is_last_of_day:
                exit_i = j
                break
            if not same_day:
                # ya cruzamos a otro dia sin disparar salida: forzar salida en la
                # ultima barra del dia de entrada (deberia haberse capturado arriba,
                # pero por seguridad salimos aqui mismo, una barra antes)
                exit_i = j
                break
        if exit_i is None:
            exit_i = n - 1
        exits.iloc[exit_i] = True

    return entries, exits