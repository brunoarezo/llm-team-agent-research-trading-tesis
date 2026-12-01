import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (10, 36, "int"),
    "dd_max": (0.05, 0.50, "float"),
    "hold": (10, 48, "int"),
}


def _max_drawdown_window(arr):
    # Devuelve la devolucion maxima del camino de cierres dentro del array:
    # max( cummax(arr) - arr )
    runmax = np.maximum.accumulate(arr)
    return np.max(runmax - arr)


def indicators(df, n, dd_max, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Todo lo que sigue usa EXCLUSIVAMENTE datos hasta t-1 (shift(1) sobre una
    # ventana rolling que, por defecto, termina en la barra actual).

    # M_max: maximo de los cierres de t-n .. t-1
    M_max = close.rolling(window=n, min_periods=n).max().shift(1)

    # G: devolucion maxima del camino de cierres dentro de t-n .. t-1
    G = (
        close.rolling(window=n, min_periods=n)
        .apply(_max_drawdown_window, raw=True)
        .shift(1)
    )

    # R: rango (maximo de maximos menos minimo de minimos) de t-n .. t-1
    R = (
        high.rolling(window=n, min_periods=n).max()
        - low.rolling(window=n, min_periods=n).min()
    ).shift(1)

    # S: nivel de invalidacion, minimo de los minimos de t-6 .. t-1
    # (ventana de longitud CONSTANTE 6, independiente de n y de hold)
    S = low.rolling(window=6, min_periods=6).min().shift(1)

    close_prev = close.shift(1)
    close_tn = close.shift(n)

    ratio_dd = G / R.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "M_max": M_max,
            "G": G,
            "R": R,
            "S": S,
            "close_prev": close_prev,
            "close_tn": close_tn,
            "dd_ratio": ratio_dd,
            "dd_max_thr": dd_max * R,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, dd_max, hold):
    ind = indicators(df, n, dd_max, hold)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    n_bars = len(df)

    cond1 = (df["close"] > ind["M_max"]).to_numpy()
    cond2 = (ind["close_prev"] > ind["close_tn"]).to_numpy()
    cond3 = (ind["G"] <= dd_max * ind["R"]).to_numpy()

    valid = (
        ind["M_max"].notna()
        & ind["G"].notna()
        & ind["R"].notna()
        & ind["S"].notna()
        & ind["close_prev"].notna()
        & ind["close_tn"].notna()
    ).to_numpy()

    raw_signal = cond1 & cond2 & cond3 & valid

    hours = df.index.hour
    is_zero_hour = hours == 0

    # La barra de 00:00 no puede ser barra de DECISION
    raw_signal = raw_signal & (~is_zero_hour)

    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    def next_operable(idx):
        # Primer indice >= idx que no sea una barra de 00:00.
        j = idx
        while j < n_bars and is_zero_hour[j]:
            j += 1
        return j

    min_start = max(n, 6)

    in_position = False
    entry_bar = -1
    S_level = np.nan
    exit_due_to_hold_bar = -1

    i = min_start
    while i < n_bars - 1:
        if not in_position:
            if raw_signal[i]:
                exec_bar = next_operable(i + 1)
                if exec_bar >= n_bars:
                    i += 1
                    continue
                # Nivel de invalidacion congelado en la barra de decision i,
                # ventana cerrada de longitud constante 6: low[i-6 .. i-1]
                S_level = np.min(low[i - 6 : i])

                entries[exec_bar] = True
                entry_bar = exec_bar
                in_position = True
                exit_due_to_hold_bar = entry_bar + hold
                i = exec_bar
            else:
                i += 1
        else:
            # Chequeo de stop: cierre de la barra actual por debajo de S
            if close[i] < S_level:
                exit_bar = next_operable(i + 1)
                if exit_bar >= n_bars:
                    exit_bar = n_bars - 1
                exits[exit_bar] = True
                in_position = False
                i = exit_bar
                continue

            # Chequeo de tenencia maxima (hold barras desde la entrada)
            if i >= exit_due_to_hold_bar:
                exit_bar = i
                if is_zero_hour[exit_bar]:
                    exit_bar = next_operable(exit_bar + 1)
                    if exit_bar >= n_bars:
                        exit_bar = n_bars - 1
                exits[exit_bar] = True
                in_position = False
                i = exit_bar
                continue

            i += 1

    # Si quedo una posicion abierta al final de la serie, se cierra en la
    # ultima barra operable disponible.
    if in_position:
        last_bar = n_bars - 1
        if is_zero_hour[last_bar]:
            j = last_bar
            while j > 0 and is_zero_hour[j]:
                j -= 1
            last_bar = j
        exits[last_bar] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)

    return entries_s, exits_s