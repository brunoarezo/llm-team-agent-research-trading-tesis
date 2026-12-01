import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "hora_entrada": (8, 18, "int"),
    "hold_bars": (1, 8, "int"),
    "tp_atr": (0.5, 4.0, "float"),
}


def _atr14(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=14, min_periods=14).mean()


def indicators(df, dia_semana, hora_entrada, hold_bars, tp_atr):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    atr14 = _atr14(df)

    # Retorno de la sesión previa completamente cerrada (día calendario anterior)
    day_key = pd.Series(idx.normalize(), index=idx)
    daily_open = df["open"].groupby(day_key).transform("first")
    daily_close = df["close"].groupby(day_key).transform("last")
    prev_day_open = daily_open.groupby(day_key).transform("first")
    prev_day_close = daily_close.groupby(day_key).transform("first")

    unique_days = day_key.drop_duplicates()
    day_open_map = daily_open.groupby(day_key).first()
    day_close_map = daily_close.groupby(day_key).first()
    prev_days = unique_days.shift(1)
    prev_open_series = pd.Series(prev_days.map(day_open_map).values, index=unique_days.index)
    prev_close_series = pd.Series(prev_days.map(day_close_map).values, index=unique_days.index)

    day_to_prev_open = dict(zip(unique_days.values, prev_open_series.values))
    day_to_prev_close = dict(zip(unique_days.values, prev_close_series.values))

    prev_session_open = day_key.map(day_to_prev_open)
    prev_session_close = day_key.map(day_to_prev_close)
    prev_session_return = prev_session_close - prev_session_open

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["hour"] = hour
    out["atr14"] = atr14
    out["prev_session_open"] = prev_session_open
    out["prev_session_close"] = prev_session_close
    out["prev_session_return"] = prev_session_return
    out["is_target_bar"] = (dow == dia_semana) & (hour == hora_entrada)
    return out


def generate_signals(df, dia_semana, hora_entrada, hold_bars, tp_atr):
    ind = indicators(df, dia_semana, hora_entrada, hold_bars, tp_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_target = ind["is_target_bar"].to_numpy()
    prev_ret = ind["prev_session_return"].to_numpy()
    atr = ind["atr14"].to_numpy()
    close = df["close"].to_numpy()

    valid_entry = is_target & (prev_ret < 0) & (~np.isnan(prev_ret)) & (~np.isnan(atr))

    entry_indices = np.where(valid_entry)[0]

    in_position_until = -1
    for i in entry_indices:
        if i <= in_position_until:
            continue
        entry_price = close[i]
        entry_atr = atr[i]
        if not np.isfinite(entry_price) or not np.isfinite(entry_atr):
            continue

        entries.iloc[i] = True

        exit_idx = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_j + 1):
            cum_ret = close[j] - entry_price
            if cum_ret > tp_atr * entry_atr:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = max_j

        exits.iloc[exit_idx] = True
        in_position_until = exit_idx

    return entries, exits