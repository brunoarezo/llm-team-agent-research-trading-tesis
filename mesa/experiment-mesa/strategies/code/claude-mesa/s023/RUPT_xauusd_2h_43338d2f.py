import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_high": (20, 160, "int"),
    "conf_atr": (-1.0, 0.5, "float"),
    "hold": (1, 4, "int"),
}

_SESSION_HOURS = {10, 12, 14, 16, 18, 20}
_HARD_STOP_BARS = 8
_FIRST_ATTEMPT_LOOKBACK = 3


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, k_high, conf_atr, hold):
    close = df["close"]
    high = df["high"]

    tr = _true_range(df)
    atr20 = tr.rolling(window=20, min_periods=20).mean()
    atr20_pct = (atr20 / close) * 100.0

    # Nivel: maximo de los highs desde t-k_high hasta t-1 (barras ya cerradas,
    # excluye la barra en curso).
    level = high.shift(1).rolling(window=k_high, min_periods=k_high).max()

    breached = high > level
    close_confirm_threshold = level + conf_atr * atr20
    close_confirms = close >= close_confirm_threshold

    # Primer asalto: el nivel no fue perforado en ninguna de las 3 barras previas.
    breached_prev_any = breached.shift(1).rolling(window=_FIRST_ATTEMPT_LOOKBACK, min_periods=1).max().fillna(0).astype(bool)
    first_attempt = ~breached_prev_any

    hour = pd.Series(df.index.hour, index=df.index)
    in_session = hour.isin(_SESSION_HOURS)

    out = pd.DataFrame(index=df.index)
    out["atr20_pct"] = atr20_pct
    out["level"] = level
    out["close_confirm_threshold"] = close_confirm_threshold
    out["breached"] = breached
    out["close_confirms"] = close_confirms
    out["first_attempt"] = first_attempt
    out["in_session"] = in_session
    return out


def generate_signals(df, k_high, conf_atr, hold):
    n = len(df)
    ind = indicators(df, k_high, conf_atr, hold)

    valid = ind["level"].notna() & ind["atr20_pct"].notna()

    raw_signal = (
        ind["breached"]
        & ind["close_confirms"]
        & ind["first_attempt"]
        & ind["in_session"]
        & valid
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low = df["low"]
    hour = pd.Series(df.index.hour, index=df.index)
    in_session_arr = ind["in_session"].to_numpy()

    raw_signal_arr = raw_signal.to_numpy()
    low_arr = low.to_numpy()
    close_arr = df["close"].to_numpy()

    position_open = False
    exit_idx_pending = -1

    def _next_executable(idx_from):
        # Devuelve el primer indice >= idx_from cuya barra sea operable
        # (pertenece al conjunto horario y no es la barra de las 00:00).
        j = idx_from
        while j < n and not in_session_arr[j]:
            j += 1
        return j

    i = 0
    while i < n:
        if not position_open:
            if raw_signal_arr[i]:
                entries.iloc[i] = True
                position_open = True
                entry_idx = i
                signal_low = low_arr[i]
                hold_target_idx = entry_idx + hold
                hard_stop_idx = entry_idx + _HARD_STOP_BARS
                invalidated = False
                j = entry_idx + 1
                exit_fired_idx = None
                while j < n:
                    if close_arr[j] < signal_low:
                        invalidated = True
                        exit_fired_idx = j
                        break
                    if j >= hold_target_idx:
                        exit_fired_idx = j
                        break
                    if j >= hard_stop_idx:
                        exit_fired_idx = j
                        break
                    j += 1
                if exit_fired_idx is None:
                    exit_fired_idx = n - 1
                # Postergar la salida a la siguiente barra operable si la
                # barra de salida no pertenece al conjunto horario.
                final_exit_idx = _next_executable(exit_fired_idx)
                if final_exit_idx >= n:
                    final_exit_idx = n - 1
                exits.iloc[final_exit_idx] = True
                position_open = False
                i = final_exit_idx + 1
                continue
        i += 1

    return entries, exits