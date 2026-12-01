import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_comp": (5, 30, "int"),
    "comp_k": (0.5, 0.95, "float"),
    "stop_atr": (0.5, 3.0, "float"),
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


def indicators(df, n_comp, comp_k, stop_atr):
    n_comp = int(n_comp)

    tr = _true_range(df)

    atr12 = tr.rolling(12).mean()
    atr_ncomp = tr.rolling(n_comp).mean()
    atr60 = tr.rolling(60).mean()

    # Nivel de quiebre: maximo de los cierres de las 6 barras previas
    # (ventana constante de una jornada), excluyendo la barra actual.
    level = df["close"].rolling(6).max().shift(1)

    # Compresion medida en t-1 con ambas ventanas multiplo de 6 barras,
    # de modo que el perfil horario se cancela entre numerador y denominador.
    comp_raw = atr_ncomp / atr60
    comp = comp_raw.shift(1)

    risk = stop_atr * atr12

    out = pd.DataFrame(index=df.index)
    out["atr12"] = atr12
    out["atr_ncomp"] = atr_ncomp
    out["atr60"] = atr60
    out["level"] = level
    out["comp"] = comp
    out["comp_k"] = comp_k
    out["risk"] = risk
    return out


def generate_signals(df, n_comp, comp_k, stop_atr):
    ind = indicators(df, n_comp, comp_k, stop_atr)

    signal_cond = (df["close"] > ind["level"]) & (ind["comp"] <= comp_k)
    signal_cond = signal_cond.fillna(False)

    n = len(df)
    hours = df.index.hour.to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    open_ = df["open"].to_numpy()
    atr12 = ind["atr12"].to_numpy()
    sig = signal_cond.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    def next_exec_index(j):
        # Ejecucion normal en j+1; si esa barra es la de 00:00, se pospone
        # a la de 04:00 (j+2).
        if j + 1 >= n:
            return None
        if hours[j + 1] == 0:
            if j + 2 >= n:
                return None
            return j + 2
        return j + 1

    in_pos = False
    pending_exit_idx = None
    entry_i = -1
    stop_level = np.nan
    target_level = np.nan

    for i in range(n):
        if pending_exit_idx is not None and i == pending_exit_idx:
            exits[i] = True
            in_pos = False
            pending_exit_idx = None
            entry_i = -1
            continue

        if in_pos and pending_exit_idx is None:
            bars_held = i - entry_i
            hit_stop = low[i] <= stop_level
            hit_target = high[i] >= target_level
            time_cap = bars_held >= 12
            if hit_stop or hit_target or time_cap:
                exec_idx = next_exec_index(i)
                if exec_idx is None:
                    exits[i] = True
                    in_pos = False
                else:
                    pending_exit_idx = exec_idx
            continue

        if (not in_pos) and pending_exit_idx is None:
            if sig[i] and not np.isnan(atr12[i]):
                # Entrada se ejecuta al open de i+1; si esa barra es la de
                # 00:00 la senal se descarta por completo (no se entra).
                if i + 1 < n and hours[i + 1] != 0:
                    entry_idx = i + 1
                    entry_price = open_[entry_idx]
                    risk = stop_atr * atr12[i]
                    if risk > 0 and not np.isnan(risk):
                        entries[entry_idx] = True
                        stop_level = entry_price - risk
                        target_level = entry_price + 2.0 * risk
                        in_pos = True
                        entry_i = entry_idx

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits