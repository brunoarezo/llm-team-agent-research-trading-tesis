import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_debil": (-0.80, -0.15, "float"),
    "mult_vol": (1.0, 2.0, "float"),
    "n_vol": (10, 60, "int"),
    "hold_bars": (1, 4, "int"),
    "stop": (-4.0, -1.0, "float"),
}


def _session_date(index):
    return pd.Series(index.date, index=index)


def indicators(df, umbral_debil, mult_vol, n_vol, hold_bars, stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    dates = _session_date(df.index)
    # última barra cerrada de cada fecha -> is_last_bar
    is_last_bar = (dates != dates.shift(-1)).fillna(True)

    ret_close = close.pct_change()

    rng = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / rng

    # volumen de las barras marcadas como última de sesión, media móvil causal
    last_bar_volume = df["volume"].where(is_last_bar)
    vol_ma = last_bar_volume.ffill().rolling(window=n_vol, min_periods=1).mean().shift(1)

    vol_ratio = df["volume"] / vol_ma

    out = pd.DataFrame({
        "is_last_bar": is_last_bar.astype(float),
        "ret_close": ret_close,
        "close_pos_in_range": close_pos_in_range,
        "vol_ma_last_bars": vol_ma,
        "vol_ratio": vol_ratio,
    }, index=df.index)
    return out


def generate_signals(df, umbral_debil, mult_vol, n_vol, hold_bars, stop):
    ind = indicators(df, umbral_debil, mult_vol, n_vol, hold_bars, stop)
    close = df["close"]

    is_last_bar = ind["is_last_bar"] > 0.5
    weak_return = ind["ret_close"] <= (umbral_debil / 100.0)
    high_volume = ind["vol_ratio"] >= mult_vol
    lower_third = ind["close_pos_in_range"] <= (1.0 / 3.0)

    entry_signal = is_last_bar & weak_return & high_volume & lower_third
    entry_signal = entry_signal.fillna(False)

    dates = _session_date(df.index)
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.flatnonzero(entry_signal.values)
    close_vals = close.values
    dates_vals = dates.values

    in_position = False
    entry_pos = -1
    bars_held_in_next_session = 0
    next_session_start = -1

    i = 0
    open_trades = []  # list of (entry_pos, entry_price, next_session_start_pos)

    entry_positions_set = set(entry_idx_positions.tolist())

    active_entry_price = None
    active_entry_count_in_session = 0
    active_session_start = None
    position_open = False

    for i in range(n):
        if position_open:
            # comprobar stop
            cum_ret = (close_vals[i] - active_entry_price) / active_entry_price
            is_first_bar_of_session = (i == 0) or (dates_vals[i] != dates_vals[i - 1])

            if is_first_bar_of_session and i > active_session_start:
                # salida en la primera barra de la sesión siguiente
                exits.iloc[i] = True
                position_open = False
                continue

            if cum_ret <= (stop / 100.0):
                exits.iloc[i] = True
                position_open = False
                continue

            if active_bars_count >= hold_bars:
                exits.iloc[i] = True
                position_open = False
                continue

            active_bars_count += 1

        if i in entry_positions_set and not position_open:
            entries.iloc[i] = True
            position_open = True
            active_entry_price = close_vals[i]
            active_session_start = i
            active_bars_count = 0

    return entries, exits