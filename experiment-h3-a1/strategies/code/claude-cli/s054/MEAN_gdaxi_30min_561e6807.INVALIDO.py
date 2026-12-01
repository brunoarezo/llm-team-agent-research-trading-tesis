import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_thresh": (0.15, 1.2, "float"),
    "close_pos": (0.1, 0.6, "float"),
    "hold_bars": (3, 20, "int"),
    "stop_atr": (0.3, 2.0, "float"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def _session_atr(df, session, n_sessions):
    daily_high = df["high"].groupby(session).max()
    daily_low = df["low"].groupby(session).min()
    daily_close = df["close"].groupby(session).last()
    prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(n_sessions, min_periods=n_sessions).mean().shift(1)
    return atr_daily


def indicators(df, gap_thresh, close_pos, hold_bars, stop_atr):
    session = _session_id(df.index)

    is_first_bar = session.ne(session.shift(1))
    is_first_bar.iloc[0] = True

    prev_session_close = df["close"].where(is_first_bar.shift(1).fillna(False).astype(bool))
    prev_session_close = df["close"].shift(1)
    last_bar_of_prev_session = df["close"].where(is_first_bar.shift(-1, fill_value=False))
    # Cierre de la última barra de la sesión anterior, propagado hacia adelante
    prev_close_at_session_end = df["close"].where(is_first_bar.shift(-1).fillna(False).astype(bool))
    prev_close_at_session_end = prev_close_at_session_end.ffill()
    prev_close_at_session_end = prev_close_at_session_end.shift(1)

    atr_daily = _session_atr(df, session, 20)
    atr_by_session = session.map(atr_daily)

    open_first = df["open"].where(is_first_bar)
    open_first_ffilled_within_session = open_first.copy()
    # broadcast la apertura de la primera barra a toda la sesión (para referencia)
    gap = (open_first - prev_close_at_session_end) / atr_by_session
    gap_norm = gap.reindex(df.index)

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos_in_bar = (df["close"] - df["low"]) / bar_range

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["prev_session_close"] = prev_close_at_session_end
    out["atr_daily"] = atr_by_session
    out["gap_norm"] = gap_norm
    out["close_pos_in_bar"] = close_pos_in_bar
    out["session_id"] = pd.Categorical(session).codes.astype(float)
    return out


def generate_signals(df, gap_thresh, close_pos, hold_bars, stop_atr):
    ind = indicators(df, gap_thresh, close_pos, hold_bars, stop_atr)
    session = _session_id(df.index)
    is_first_bar = ind["is_first_bar"].astype(bool)

    gap_norm = ind["gap_norm"]
    cpos = ind["close_pos_in_bar"]
    prev_close = ind["prev_session_close"]
    atr = ind["atr_daily"]

    entry_condition = (
        is_first_bar
        & (gap_norm < -gap_thresh)
        & (cpos >= close_pos)
        & gap_norm.notna()
        & prev_close.notna()
        & atr.notna()
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    session_arr = session.to_numpy()
    is_first_arr = is_first_bar.to_numpy()
    close_arr = df["close"].to_numpy()
    low_arr = df["low"].to_numpy()
    prev_close_arr = prev_close.to_numpy()
    atr_arr = atr.to_numpy()

    for pos in entry_positions:
        sess = session_arr[pos]
        entry_low = low_arr[pos]
        entry_atr = atr_arr[pos]
        if not np.isfinite(entry_atr):
            continue
        stop_level = entry_low - stop_atr * entry_atr
        target_level = prev_close_arr[pos]

        exit_idx = None
        bars_held = 0
        j = pos + 1
        while j < n and session_arr[j] == sess:
            bars_held += 1
            hit_target = close_arr[j] >= target_level
            hit_stop = close_arr[j] <= stop_level
            hit_time = bars_held >= hold_bars
            is_session_end = (j + 1 >= n) or (session_arr[j + 1] != sess)

            if hit_target or hit_stop or hit_time or is_session_end:
                exit_idx = j
                break
            j += 1
        else:
            # sesión terminó exactamente en pos+? nunca alcanzado por el while
            pass

        if exit_idx is None:
            # no quedan barras en la sesión tras la entrada: cerrar en la propia
            # última barra disponible de esa sesión (no debería ocurrir salvo
            # que la entrada sea la última barra de la sesión)
            k = pos
            while k + 1 < n and session_arr[k + 1] == sess:
                k += 1
            exit_idx = k

        exits.iloc[exit_idx] = True

    return entries, exits