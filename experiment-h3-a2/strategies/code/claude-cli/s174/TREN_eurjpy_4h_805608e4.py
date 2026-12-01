import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_don": (15, 90, "int"),        # ventana del canal de Donchian de entrada (breakout alcista)
    "n_don_out": (5, 40, "int"),      # ventana del canal de Donchian de salida (ruptura bajista)
    "n_mom": (5, 40, "int"),          # ventana de momentum y de persistencia del signo
    "atr_mult": (1.0, 6.0, "float"),  # multiplicador del ATR(14) para el stop trailing
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_don, n_don_out, n_mom, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal de Donchian de entrada: máximo de las n_don barras ANTERIORES
    # (excluye la barra actual gracias al shift(1)).
    donchian_high_entry = high.rolling(window=n_don).max().shift(1)

    # Canal de Donchian de salida: mínimo de las n_don_out barras ANTERIORES.
    donchian_low_exit = low.rolling(window=n_don_out).min().shift(1)

    # Momentum acumulado de las últimas n_mom barras (dato ya disponible al
    # cierre de la barra actual, sin mirar al futuro).
    mom_ret = close / close.shift(n_mom) - 1.0

    # Persistencia del signo: proporción de cierres al alza en las últimas
    # n_mom barras (incluye la barra actual, que ya cerró).
    up_close = (close.diff() > 0).astype(float)
    persistence_ratio = up_close.rolling(window=n_mom).sum() / float(n_mom)

    # ATR(14) causal, sin ventana centrada ni datos futuros.
    tr = _true_range(df)
    atr = tr.rolling(window=14).mean()

    # Nivel de stop trailing informativo (solo como referencia continua;
    # el uso path-dependent real ocurre en generate_signals).
    trailing_stop_ref = high - atr_mult * atr

    out = pd.DataFrame(
        {
            "donchian_high_entry": donchian_high_entry,
            "donchian_low_exit": donchian_low_exit,
            "mom_ret": mom_ret,
            "persistence_ratio": persistence_ratio,
            "atr": atr,
            "trailing_stop_ref": trailing_stop_ref,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_don, n_don_out, n_mom, atr_mult):
    ind = indicators(df, n_don, n_don_out, n_mom, atr_mult)

    close = df["close"]
    high = df["high"]

    donchian_high_entry = ind["donchian_high_entry"]
    donchian_low_exit = ind["donchian_low_exit"]
    mom_ret = ind["mom_ret"]
    persistence_ratio = ind["persistence_ratio"]
    atr = ind["atr"]

    entry_raw = (
        (close > donchian_high_entry)
        & (mom_ret > 0)
        & (persistence_ratio >= 0.55)
    )

    valid = (
        donchian_high_entry.notna()
        & donchian_low_exit.notna()
        & mom_ret.notna()
        & persistence_ratio.notna()
        & atr.notna()
    )
    entry_raw = entry_raw & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    donchian_low_exit_vals = donchian_low_exit.to_numpy()
    mom_ret_vals = mom_ret.to_numpy()
    atr_vals = atr.to_numpy()
    entry_raw_vals = entry_raw.to_numpy()
    valid_vals = valid.to_numpy()

    in_position = False
    highest_since_entry = -np.inf

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for t in range(n):
        if not in_position:
            if entry_raw_vals[t]:
                entries_arr[t] = True
                in_position = True
                highest_since_entry = high_vals[t]
        else:
            if high_vals[t] > highest_since_entry:
                highest_since_entry = high_vals[t]

            if not valid_vals[t] or np.isnan(atr_vals[t]):
                continue

            stop_price = highest_since_entry - atr_mult * atr_vals[t]

            exit_channel = close_vals[t] < donchian_low_exit_vals[t]
            exit_mom = mom_ret_vals[t] < 0
            exit_stop = close_vals[t] < stop_price

            if exit_channel or exit_mom or exit_stop:
                exits_arr[t] = True
                in_position = False
                highest_since_entry = -np.inf

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits