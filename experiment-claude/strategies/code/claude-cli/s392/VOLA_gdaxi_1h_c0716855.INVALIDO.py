import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_min_bps": (5.0, 40.0, "float"),
    "trend_len": (100, 300, "int"),
    "hold_bars": (4, 12, "int"),
}


def indicators(df, gap_min_bps, trend_len, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    # fecha de calendario de cada barra, para detectar la primera barra de cada sesión
    dates = pd.Series(df.index.normalize(), index=df.index)
    is_first_bar = dates.ne(dates.shift(1))
    if len(is_first_bar) > 0:
        is_first_bar.iloc[0] = True

    # cierre de la última barra de la sesión anterior (en la primera barra de una
    # nueva sesión, el close.shift(1) es exactamente ese cierre previo)
    prev_close = close.shift(1)

    # hueco bajista en puntos básicos respecto al cierre de la sesión anterior
    gap_bps = (prev_close - open_) / prev_close * 10000.0

    # posición del cierre dentro del rango de la barra (0 = low, 1 = high)
    rng = (high - low)
    close_pos = (close - low) / rng.replace(0.0, np.nan)

    # tendencia primaria
    sma = close.rolling(trend_len, min_periods=trend_len).mean()

    out = pd.DataFrame(
        {
            "is_first_bar": is_first_bar.astype(float),
            "gap_bps": gap_bps,
            "close_pos": close_pos,
            "sma_trend": sma,
            "prev_session_close": prev_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_min_bps, trend_len, hold_bars):
    ind = indicators(df, gap_min_bps, trend_len, hold_bars)

    close = df["close"].values
    is_first_bar = ind["is_first_bar"].values.astype(bool)
    gap_bps = ind["gap_bps"].values
    close_pos = ind["close_pos"].values
    sma = ind["sma_trend"].values
    prev_close = ind["prev_session_close"].values

    n = len(df)

    valid = (~np.isnan(gap_bps)) & (~np.isnan(close_pos)) & (~np.isnan(sma))

    # condición completa evaluada SOLO sobre la primera barra ya cerrada de la sesión:
    # (1) hueco bajista real, (2) absorbido dentro de la propia barra,
    # (3) tendencia primaria intacta
    setup_ok = (
        is_first_bar
        & valid
        & (gap_bps >= gap_min_bps)
        & (close_pos >= 0.6)
        & (close > sma)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target_level = np.nan

    for i in range(n):
        if not in_position:
            # la entrada ocurre en la apertura de la barra SIGUIENTE a la barra
            # donde se confirmó el setup (uso exclusivo de información ya cerrada)
            if i > 0 and setup_ok[i - 1]:
                entries[i] = True
                in_position = True
                entry_idx = i
                target_level = prev_close[i - 1]
        else:
            bars_held = i - entry_idx
            cond_gap_closed = (not np.isnan(target_level)) and (close[i] > target_level)
            cond_trend_break = (not np.isnan(sma[i])) and (close[i] < sma[i])
            cond_hold = bars_held >= hold_bars

            if cond_gap_closed or cond_trend_break or cond_hold:
                exits[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits