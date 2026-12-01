import numpy as np
import pandas as pd

PARAM_SPACE = {
    "L": (7, 80, "int"),
    "tight_mult": (0.2, 1.5, "float"),
    "hold": (3, 40, "int"),
}

SHELF = 6  # ventana de la repisa, longitud constante, no parametrizable


def indicators(df, L, tight_mult, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Repisa: ventana de 6 barras excluyendo la barra actual (t-6..t-1)
    Hc = high.rolling(SHELF).max().shift(1)
    Lc = low.rolling(SHELF).min().shift(1)
    Rc = Hc - Lc

    # Tramo largo: ventana de L barras excluyendo la barra actual (t-L..t-1)
    HL = high.rolling(L).max().shift(1)
    LL = low.rolling(L).min().shift(1)
    RL = HL - LL

    # Techo anterior a la repisa: max de los maximos entre t-L y t-7
    # equivalente a: max de rolling(L) hasta t-7, excluyendo las ultimas 6 barras
    H_pre = high.rolling(L - SHELF).max().shift(1 + SHELF)

    # Maximo de cierres previos sobre el tramo largo (t-L..t-1)
    close_max_L = close.rolling(L).max().shift(1)

    scale = tight_mult * np.sqrt(SHELF / L)
    tight_threshold = scale * RL

    return pd.DataFrame({
        "Hc": Hc,
        "Lc": Lc,
        "Rc": Rc,
        "RL": RL,
        "H_pre": H_pre,
        "close_max_L": close_max_L,
        "tight_threshold": tight_threshold,
    }, index=df.index)


def generate_signals(df, L, tight_mult, hold):
    ind = indicators(df, L, tight_mult, hold)
    close = df["close"]

    cond_breakout = close > ind["close_max_L"]
    cond_tight = ind["Rc"] <= ind["tight_threshold"]
    cond_top = ind["Hc"] >= ind["H_pre"]

    valid = ind["Hc"].notna() & ind["Lc"].notna() & ind["RL"].notna() & ind["H_pre"].notna() & ind["close_max_L"].notna()

    signal = cond_breakout & cond_tight & cond_top & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sig_idx = np.flatnonzero(signal.to_numpy())
    Lc_vals = ind["Lc"].to_numpy()
    close_vals = close.to_numpy()

    in_position = False
    entry_bar = -1
    stop_level = np.nan
    i = 0
    sig_ptr = 0
    num_sig = len(sig_idx)

    pos = 0
    while pos < n:
        if not in_position:
            # buscar la siguiente senal valida en o despues de pos
            while sig_ptr < num_sig and sig_idx[sig_ptr] < pos:
                sig_ptr += 1
            if sig_ptr >= num_sig:
                break
            t = sig_idx[sig_ptr]
            sig_ptr += 1
            exec_bar = t + 1
            if exec_bar >= n:
                break
            entries.iloc[exec_bar] = True
            in_position = True
            entry_bar = exec_bar
            stop_level = Lc_vals[t]
            pos = exec_bar + 1
        else:
            # evaluar barra pos: cierre bajo stop o tiempo cumplido
            bars_held = pos - entry_bar
            if close_vals[pos] < stop_level:
                exit_bar = pos + 1
                if exit_bar < n:
                    exits.iloc[exit_bar] = True
                else:
                    exits.iloc[pos] = True
                in_position = False
                pos = pos + 1
                if exit_bar < n:
                    pos = exit_bar + 1
                continue
            elif bars_held >= hold:
                exits.iloc[pos] = True
                in_position = False
                pos = pos + 1
                continue
            else:
                pos += 1

    if in_position:
        exits.iloc[n - 1] = True

    return entries, exits