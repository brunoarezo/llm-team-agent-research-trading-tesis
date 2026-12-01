import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_atr": (0.3, 3.0, "float"),
    "atr_period": (5, 30, "int"),
    "max_bars": (2, 12, "int"),
    "range_mult": (0.3, 2.5, "float"),
}

# Sesión americana regular (NYSE/Nasdaq): 09:30 - 16:00.
# Con barras de 30min, la barra que abre a las 15:30 es la última de la sesión
# (cierra exactamente a las 16:00), por eso se usa como gatillo de salida forzosa.
_SESSION_START = pd.Timestamp("09:30").time()
_SESSION_END = pd.Timestamp("16:00").time()
_LAST_BAR_START = pd.Timestamp("15:30").time()


def _atr(df, atr_period):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / atr_period, adjust=False, min_periods=atr_period).mean()


def indicators(df, k_atr, atr_period, max_bars, range_mult):
    atr = _atr(df, atr_period)
    # ATR "de la barra anterior" a las dos barras de caída (evita look-ahead).
    atr_prev2 = atr.shift(2)

    two_bar_drop = df["close"] - df["close"].shift(2)
    two_bar_range = (df["high"] - df["low"]) + (
        df["high"].shift(1) - df["low"].shift(1)
    )

    drop_threshold = -k_atr * atr_prev2
    range_threshold = range_mult * atr_prev2

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev2"] = atr_prev2
    out["two_bar_drop"] = two_bar_drop
    out["two_bar_range"] = two_bar_range
    out["drop_threshold"] = drop_threshold
    out["range_threshold"] = range_threshold
    return out


def generate_signals(df, k_atr, atr_period, max_bars, range_mult):
    ind = indicators(df, k_atr, atr_period, max_bars, range_mult)

    down1 = df["close"] < df["close"].shift(1)
    down2 = df["close"].shift(1) < df["close"].shift(2)

    session_time = pd.Series(df.index.time, index=df.index)
    in_session = (session_time >= _SESSION_START) & (session_time < _SESSION_END)
    last_bar_session = session_time >= _LAST_BAR_START

    drop_cond = ind["two_bar_drop"] < ind["drop_threshold"]
    range_cond = ind["two_bar_range"] > ind["range_threshold"]
    valid = ind["atr_prev2"].notna()

    raw_entry = (
        in_session
        & ~last_bar_session
        & down1
        & down2
        & drop_cond
        & range_cond
        & valid
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    raw_entry_arr = raw_entry.to_numpy()
    last_bar_arr = last_bar_session.to_numpy()

    in_position = False
    entry_high = np.nan
    bars_in_trade = 0

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            exit_now = (
                close[i] > entry_high
                or bars_in_trade >= max_bars
                or last_bar_arr[i]
            )
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_high = np.nan
                bars_in_trade = 0
        else:
            if raw_entry_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_high = high[i]
                bars_in_trade = 0

    return entries, exits