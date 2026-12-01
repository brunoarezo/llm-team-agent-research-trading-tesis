import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0.0, 23.0, "float"),
    "hold_bars": (2, 15, "int"),
    "stop_atr": (1.0, 5.0, "float"),
    "atr_n": (5, 30, "int"),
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


def indicators(df, hora_entrada, hold_bars, stop_atr, atr_n):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    date = pd.Series(idx.normalize(), index=idx)

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["hour"] = hour

    # Grid horario fijo de barras 4h (00,04,08,12,16,20), conocido de antemano
    # por el timeframe declarado -> no depende de datos futuros ni de precio.
    hours_grid = np.arange(0, 24, 4)
    diffs = np.abs(hours_grid.astype(float) - float(hora_entrada))
    diffs_circular = np.minimum(diffs, 24 - diffs)
    target_hour = int(hours_grid[np.argmin(diffs_circular)])
    out["target_hour"] = target_hour

    is_friday = dow == 4
    out["is_friday"] = is_friday.astype(int)

    # Referencia de apertura del dia (primera barra del dia), conocida desde
    # que arranca el propio dia -> nunca es informacion posterior a la barra actual.
    day_open = df["open"].groupby(date).transform("first")
    out["day_open_ref"] = day_open

    is_candidate_hour = hour == target_hour
    candidate_mask = is_friday & is_candidate_hour

    # Si hubiera mas de una barra con esa hora en el mismo dia, quedarse con la primera.
    cum_within_day = candidate_mask.astype(int).groupby(date).cumsum()
    candidate_mask = candidate_mask & (cum_within_day == 1)
    out["candidate_mask"] = candidate_mask.astype(int)

    # Retorno del tramo de viernes ya cerrado: desde la primera barra del dia
    # hasta la barra candidata (ambas ya conocidas al cierre de la candidata).
    ret_intraday = df["close"] / day_open - 1.0
    out["ret_intraday_friday"] = ret_intraday.where(candidate_mask)

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    out["atr"] = atr

    return out


def generate_signals(df, hora_entrada, hold_bars, stop_atr, atr_n):
    ind = indicators(df, hora_entrada, hold_bars, stop_atr, atr_n)

    entries = (ind["candidate_mask"] == 1) & (ind["ret_intraday_friday"] < 0)
    entries = entries.fillna(False)
    entries = entries & ind["atr"].notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    atr = ind["atr"].to_numpy()
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()

    entry_idx_list = np.where(entries.to_numpy())[0]

    for entry_i in entry_idx_list:
        entry_price = close[entry_i]
        entry_atr = atr[entry_i]
        if not np.isfinite(entry_atr):
            continue

        stop_level = entry_price - stop_atr * entry_atr
        target_exit_i = entry_i + hold_bars
        if target_exit_i >= n:
            target_exit_i = n - 1

        exit_i = target_exit_i
        for j in range(entry_i + 1, target_exit_i + 1):
            if low[j] <= stop_level:
                exit_i = j
                break

        exits.iloc[exit_i] = True

    return entries, exits