import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (8, 40, "int"),
    "drop_n": (2, 12, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "ma_n": (30, 200, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _session_mask(idx):
    # Franja fija de baja liquidez del yen: desde el cierre de contado de
    # Nueva York (~22:00 UTC) hasta la apertura de Tokio (~00:00 UTC).
    # Ventana horaria declarada, no optimizada.
    hours = idx.hour
    return (hours >= 22) | (hours < 1)


def indicators(df, atr_n, drop_n, k_atr, ma_n, stop_atr):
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    ret_n = close.pct_change(drop_n)

    ma_long = close.rolling(ma_n, min_periods=ma_n).mean().shift(1)

    # umbral de caída normalizado por volatilidad, en unidades de retorno
    drop_threshold = -k_atr * atr / close.shift(1)

    # máximo de las drop_n barras previas a la barra actual (para salida)
    rolling_max_prev = high.rolling(drop_n, min_periods=drop_n).max().shift(1)

    session = pd.Series(_session_mask(df.index), index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret_n": ret_n,
            "drop_threshold": drop_threshold,
            "ma_long": ma_long,
            "rolling_max_prev": rolling_max_prev,
            "in_session": session.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, drop_n, ma_n, k_atr, stop_atr):
    ind = indicators(df, atr_n, drop_n, k_atr, ma_n, stop_atr)
    close = df["close"]

    valid = ind["atr"].notna() & ind["ret_n"].notna() & ind["ma_long"].notna()

    in_session = ind["in_session"] > 0.5
    fell_enough = ind["ret_n"] < ind["drop_threshold"]
    carry_intact = close > ind["ma_long"]

    raw_entry = valid & in_session & fell_enough & carry_intact

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_gap_high = np.nan
    entry_atr = np.nan

    close_vals = close.values
    raw_entry_vals = raw_entry.values
    rolling_max_prev_vals = ind["rolling_max_prev"].values
    atr_vals = ind["atr"].values

    hold_max = max(drop_n * 3, 6)  # dimensionado para no exceder apertura plena de Londres

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                entry_gap_high = rolling_max_prev_vals[i]
                entry_atr = atr_vals[i]
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            gap_closed = (
                not np.isnan(entry_gap_high) and close_vals[i] > entry_gap_high
            )
            stop_hit = (
                not np.isnan(entry_atr)
                and close_vals[i] < entry_price - stop_atr * entry_atr
            )
            time_out = bars_held >= hold_max

            if gap_closed or stop_hit or time_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_gap_high = np.nan
                entry_atr = np.nan

    return entries, exits