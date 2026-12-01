import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_atr": (1.0, 4.0, "float"),
    "atr_period": (10, 30, "int"),
    "sma_period": (10, 40, "int"),
    "max_hold": (5, 40, "int"),
    "stop_atr_mult": (0.5, 2.5, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, k_atr, atr_period, sma_period, max_hold, stop_atr_mult):
    atr_period = int(atr_period)
    sma_period = int(sma_period)
    max_hold = int(max_hold)

    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    sma = df["close"].rolling(sma_period, min_periods=sma_period).mean()

    # Referencia de sesión: cierre de la última barra de las 00:00 (hora del
    # servidor), usada como ancla del retorno intradía acumulado. Se calcula
    # sin mirar al futuro: para cada día se toma el cierre de la barra 00:00
    # y se propaga hacia adelante solo dentro de ese mismo día.
    day = df.index.normalize()
    is_session_open = (df.index.hour == 0)
    session_open_close = df["close"].where(is_session_open)
    session_open_close = session_open_close.groupby(day).ffill()

    cum_return = (df["close"] - session_open_close) / session_open_close
    cum_return_atr = (df["close"] - session_open_close) / atr.replace(0, np.nan)

    is_asia_early_europe = (df.index.hour >= 0) & (df.index.hour < 8)

    stabilizing = df["close"] > df["low"].shift(1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma": sma,
            "session_open_close": session_open_close,
            "cum_return": cum_return,
            "cum_return_atr": cum_return_atr,
            "is_asia_early_europe": is_asia_early_europe,
            "stabilizing": stabilizing,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_atr, atr_period, sma_period, max_hold, stop_atr_mult):
    atr_period = int(atr_period)
    sma_period = int(sma_period)
    max_hold = int(max_hold)

    ind = indicators(df, k_atr, atr_period, sma_period, max_hold, stop_atr_mult)

    valid = ind["atr"].notna() & ind["sma"].notna() & ind["session_open_close"].notna()

    entry_condition = (
        ind["is_asia_early_europe"]
        & (ind["cum_return_atr"] < -k_atr)
        & ind["stabilizing"]
        & valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    sma_arr = ind["sma"].to_numpy()
    atr_arr = ind["atr"].to_numpy()
    entry_cond_arr = entry_condition.to_numpy()

    in_position = False
    bars_since_entry = 0
    entry_low = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
                entry_low = low[i]
                entry_atr = atr_arr[i]
        else:
            bars_since_entry += 1
            hit_sma = (not np.isnan(sma_arr[i])) and (close[i] >= sma_arr[i])
            hit_time = bars_since_entry >= max_hold
            hit_stop = (not np.isnan(entry_atr)) and (
                close[i] < (entry_low - stop_atr_mult * entry_atr)
            )

            if hit_sma or hit_time or hit_stop:
                exits.iloc[i] = True
                in_position = False
                bars_since_entry = 0
                entry_low = np.nan
                entry_atr = np.nan

    return entries, exits