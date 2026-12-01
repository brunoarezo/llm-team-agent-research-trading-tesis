import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 60, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "mult_vol": (1.2, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_vol, k_sigma, mult_vol, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret = close / close.shift(1) - 1
    sigma = ret.rolling(n_vol, min_periods=n_vol).std()
    vol_mean = volume.rolling(n_vol, min_periods=n_vol).mean()

    is_first_bar_session = pd.Series(False, index=df.index)
    day = df.index.normalize()
    is_first_bar_session[:] = day != pd.Series(day, index=df.index).shift(1)

    crash_threshold = -k_sigma * sigma
    volume_threshold = mult_vol * vol_mean

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["vol_mean"] = vol_mean
    out["crash_threshold"] = crash_threshold
    out["volume_threshold"] = volume_threshold
    out["is_first_bar_session"] = is_first_bar_session
    out["crash_flag"] = ret < crash_threshold
    out["volume_flag"] = volume > volume_threshold
    return out


def generate_signals(df, n_vol, k_sigma, mult_vol, hold_bars):
    ind = indicators(df, n_vol, k_sigma, mult_vol, hold_bars)

    crash_bar = (
        ind["crash_flag"]
        & ind["volume_flag"]
        & (~ind["is_first_bar_session"])
    )
    crash_bar = crash_bar.fillna(False)

    # Entrar en la apertura de la barra siguiente al evento (señal alineada
    # a la barra actual: se ejecuta al abrir la próxima barra por convención
    # del motor de backtest, que abre posiciones en el open de la barra
    # siguiente a la señal).
    entries = crash_bar.copy()

    n = len(df)
    day = df.index.normalize()
    exits = pd.Series(False, index=df.index)

    high = df["high"]
    close = df["close"]

    crash_high = high.where(crash_bar)

    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        entry_bar_pos = pos  # barra donde se detectó el desplome
        entry_exec_pos = pos + 1  # barra donde se ejecuta la compra (apertura)
        if entry_exec_pos >= n:
            continue

        ref_high = high.iloc[entry_bar_pos]
        entry_day = day[entry_exec_pos]

        # última barra de la sesión (siguiente barra es de otro día, o es la última fila)
        last_session_pos = entry_exec_pos
        for j in range(entry_exec_pos, n):
            if day[j] != entry_day:
                break
            last_session_pos = j

        target_pos = min(entry_exec_pos + hold_bars, last_session_pos)

        exit_pos = None
        for j in range(entry_exec_pos, last_session_pos + 1):
            if close.iloc[j] > ref_high:
                exit_pos = j
                break
            if j >= target_pos:
                exit_pos = j
                break

        if exit_pos is None:
            exit_pos = last_session_pos

        exits.iloc[exit_pos] = True

    return entries, exits