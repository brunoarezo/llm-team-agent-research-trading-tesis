import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_seq": (2, 8, "int"),
    "decay": (0.3, 0.9, "float"),
    "k_move": (0.3, 2.5, "float"),
    "atr_period": (5, 30, "int"),
    "exit_k": (0.5, 3.0, "float"),
}

# Constantes fijas (no son parámetros libres: no necesitan optimizarse
# individualmente, pero sí participan en la lógica de salida).
_STOP_K = 2.0
_MAX_BARS = 20


def indicators(df, n_seq, decay, k_move, atr_period, exit_k):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    tr = tr.fillna(high - low)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    is_bearish = (close < open_).astype(float)
    bearish_run = is_bearish.rolling(n_seq, min_periods=n_seq).sum()

    # Rango verdadero de la primera barra de la secuencia (n_seq-1 barras atrás)
    first_tr = tr.shift(n_seq - 1)
    last_tr = tr

    # Caída acumulada: suma de cuerpos bajistas (open-close) en la ventana
    body_down = (open_ - close)
    cum_drop = body_down.rolling(n_seq, min_periods=n_seq).sum()

    rng = (high - low)
    close_position = np.where(rng > 0, (close - low) / rng.replace(0, np.nan), 0.5)
    close_position = pd.Series(close_position, index=df.index).fillna(0.5)

    seq_low = low.rolling(n_seq, min_periods=n_seq).min()

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "is_bearish": is_bearish,
            "bearish_run": bearish_run,
            "first_tr": first_tr,
            "last_tr": last_tr,
            "cum_drop": cum_drop,
            "close_position": close_position,
            "seq_low": seq_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_seq, decay, k_move, atr_period, exit_k):
    ind = indicators(df, n_seq, decay, k_move, atr_period, exit_k)

    all_bearish = ind["bearish_run"] == n_seq
    contraction = ind["last_tr"] < (decay * ind["first_tr"])
    move_size = ind["cum_drop"] > (k_move * ind["atr"])
    upper_third = ind["close_position"] >= (2.0 / 3.0)

    valid = ind["atr"].notna() & ind["first_tr"].notna() & ind["cum_drop"].notna()

    raw_entry = (all_bearish & contraction & move_size & upper_third & valid).fillna(False).to_numpy()

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    atr = ind["atr"].to_numpy()
    seq_low = ind["seq_low"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    entry_high = np.nan
    stop_price = np.nan
    target_price = np.nan

    for i in range(n):
        if not in_position:
            if raw_entry[i] and not np.isnan(atr[i]) and not np.isnan(seq_low[i]):
                entries[i] = True
                in_position = True
                entry_bar = i
                entry_high = high[i]
                stop_price = seq_low[i] - _STOP_K * atr[i]
                target_price = close[i] + exit_k * atr[i]
        else:
            hit_stop = low[i] <= stop_price
            hit_breakout = close[i] > entry_high
            hit_target = close[i] >= target_price
            hit_time = (i - entry_bar) >= _MAX_BARS

            if hit_stop or hit_breakout or hit_target or hit_time:
                exits[i] = True
                in_position = False
                entry_bar = -1
                entry_high = np.nan
                stop_price = np.nan
                target_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits