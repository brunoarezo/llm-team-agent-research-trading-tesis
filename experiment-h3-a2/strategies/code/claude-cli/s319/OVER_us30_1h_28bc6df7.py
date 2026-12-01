import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (10, 60, "int"),
    "pos_rango": (0.5, 0.9, "float"),
    "hold_bars": (1, 5, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "atr_periodo": (5, 30, "int"),
}


def _session_end_mask(df):
    hours = df.index.hour
    next_hour = pd.Series(hours, index=df.index).shift(-1)
    is_last_of_day = (next_hour != hours) | next_hour.isna()
    return is_last_of_day.fillna(False).astype(bool)


def _atr(df, atr_periodo):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()
    return atr


def indicators(df, n_tendencia, pos_rango, hold_bars, stop_atr, atr_periodo):
    sma_tendencia = df["close"].shift(1).rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    rango = (df["high"] - df["low"]).replace(0, np.nan)
    pos_en_rango = (df["close"] - df["low"]) / rango

    atr = _atr(df, atr_periodo)

    is_session_end = _session_end_mask(df)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["pos_en_rango"] = pos_en_rango
    out["atr"] = atr
    out["is_session_end"] = is_session_end.astype(float)
    return out


def generate_signals(df, n_tendencia, pos_rango, hold_bars, stop_atr, atr_periodo):
    ind = indicators(df, n_tendencia, pos_rango, hold_bars, stop_atr, atr_periodo)

    is_session_end = ind["is_session_end"].astype(bool)
    close_firme = ind["pos_en_rango"] >= pos_rango
    sobre_tendencia = df["close"] > ind["sma_tendencia"]

    entry_signal = is_session_end & close_firme & sobre_tendencia
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entry_signal.values)[0]
    atr_vals = ind["atr"].values
    close_vals = df["close"].values
    low_vals = df["low"].values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0
    pos_open_i = -1

    entry_set = set(entry_idx.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0
                pos_open_i = i
        else:
            bars_held += 1
            stop_hit = False
            if not np.isnan(entry_atr) and not np.isnan(low_vals[i]):
                stop_level = entry_price - stop_atr * entry_atr
                if low_vals[i] <= stop_level:
                    stop_hit = True

            time_exit = bars_held >= hold_bars

            if stop_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
                pos_open_i = -1

    return entries, exits