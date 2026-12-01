import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "k": (0.3, 1.5, "float"),
    "lower_third_frac": (0.15, 0.45, "float"),
    "n_bars": (3, 10, "int"),
    "stop_mult": (0.8, 2.5, "float"),
}

# Franja de apertura de Nueva York (fija, no es un parámetro libre de la tesis)
_NY_OPEN_HOUR = 13
_NY_OPEN_MINUTE = 30
# Límite de seguridad para no cargar posición hacia la noche
_SESSION_END_HOUR = 21
_SESSION_END_MINUTE = 0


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


def _ny_open_mask(index):
    minutes_of_day = index.hour * 60 + index.minute
    target = _NY_OPEN_HOUR * 60 + _NY_OPEN_MINUTE
    candidate = minutes_of_day >= target
    day = index.normalize()

    ts_series = pd.Series(index, index=index)[candidate]
    if ts_series.empty:
        return pd.Series(False, index=index)
    first_per_day = ts_series.groupby(day[candidate]).min()

    mask = pd.Series(False, index=index)
    mask.loc[first_per_day.values] = True
    return mask


def indicators(df, atr_period, k, lower_third_frac, n_bars, stop_mult):
    tr = _true_range(df)
    ny_mask = _ny_open_mask(df.index)

    displacement = df["close"] - df["open"]
    bar_range = df["high"] - df["low"]
    close_pos_in_range = (df["close"] - df["low"]) / bar_range.replace(0, np.nan)

    # ATR30: media móvil de N rangos verdaderos, calculada SOLO sobre las
    # barras de apertura de Nueva York de días anteriores (shift(1) excluye
    # el propio TR de la barra evaluada, evitando autorreferencia).
    tr_on_ny_bars = tr[ny_mask]
    atr_on_ny_bars = tr_on_ny_bars.rolling(atr_period, min_periods=atr_period).mean().shift(1)
    atr30 = atr_on_ny_bars.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["displacement"] = displacement
    out["close_pos_in_range"] = close_pos_in_range
    out["atr30"] = atr30
    out["ny_open_bar"] = ny_mask.astype(float)
    return out


def generate_signals(df, atr_period, k, lower_third_frac, n_bars, stop_mult):
    ind = indicators(df, atr_period, k, lower_third_frac, n_bars, stop_mult)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ny_mask = ind["ny_open_bar"].to_numpy().astype(bool)
    displacement = ind["displacement"].to_numpy()
    atr30 = ind["atr30"].to_numpy()
    close_pos = ind["close_pos_in_range"].to_numpy()

    open_arr = df["open"].to_numpy()
    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()
    close_arr = df["close"].to_numpy()

    minutes_of_day = (df.index.hour * 60 + df.index.minute).to_numpy()
    session_end_minutes = _SESSION_END_HOUR * 60 + _SESSION_END_MINUTE

    valid_atr = ~np.isnan(atr30)
    entry_signal = (
        ny_mask
        & valid_atr
        & (displacement < -k * atr30)
        & (close_pos < lower_third_frac)
    )

    in_position = False
    entry_open = entry_close = entry_atr_val = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False

            # (a) el precio recupera el open de la barra de entrada
            if high_arr[i] >= entry_open:
                exit_now = True

            # (c) stop: cae más de stop_mult*ATR por debajo del close de entrada
            stop_level = entry_close - stop_mult * entry_atr_val
            if low_arr[i] <= stop_level:
                exit_now = True

            # (b) límite de tiempo en barras
            if bars_in_trade >= n_bars:
                exit_now = True

            # nunca mantener posición hacia la noche
            if minutes_of_day[i] >= session_end_minutes:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and entry_signal[i]:
            entries.iloc[i] = True
            in_position = True
            entry_open = open_arr[i]
            entry_close = close_arr[i]
            entry_atr_val = atr30[i]
            bars_in_trade = 0

    return entries, exits