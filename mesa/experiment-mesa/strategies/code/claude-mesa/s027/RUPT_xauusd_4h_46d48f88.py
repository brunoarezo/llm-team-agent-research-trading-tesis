import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (5, 12, "int"),
    "colchon_atr": (0.15, 0.3, "float"),
    "hold": (3, 6, "int"),
}


def indicators(df, n, colchon_atr, hold):
    hour = df.index.hour

    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(30, min_periods=30).mean()
    atr_pct = atr / df["close"]

    # nivel = max de los n highs anteriores a la barra de decision (la de decision no entra)
    nivel = df["high"].shift(1).rolling(n, min_periods=n).max()

    # procedencia: la barra que imprimio ese maximo no es de las 00:00 ni 04:00
    # identificamos, dentro de la ventana [t-n, t-1], el offset del maximo
    highs_prev = df["high"].shift(1)
    proc_ok = pd.Series(False, index=df.index)
    hours_arr = df.index.hour.values
    highs_arr = df["high"].values
    n_len = len(df)
    for i in range(n_len):
        if i - n < 0:
            continue
        window = highs_arr[i - n:i]
        if np.isnan(window).any():
            continue
        # offset del maximo dentro de la ventana (ultimo indice si hay empate, replicando idxmax comportamiento de pandas = primer maximo)
        off = int(np.argmax(window))
        idx_in_df = i - n + off
        h = hours_arr[idx_in_df]
        if h != 0 and h != 4:
            proc_ok.iloc[i] = True

    is_decision_hour = pd.Series(hour, index=df.index).isin([8, 12, 16])

    threshold = nivel * (1 + colchon_atr * atr_pct)

    cols = pd.DataFrame({
        "nivel": nivel,
        "atr_pct": atr_pct,
        "threshold": threshold,
        "proc_ok": proc_ok.astype(float),
        "is_decision_hour": is_decision_hour.astype(float),
        "close": df["close"],
    }, index=df.index)

    return cols


def generate_signals(df, n, colchon_atr, hold):
    ind = indicators(df, n, colchon_atr, hold)

    hour = df.index.hour
    is_decision_hour = ind["is_decision_hour"].astype(bool)

    decision_signal = (
        is_decision_hour
        & (df["close"] > ind["threshold"])
        & (ind["proc_ok"].astype(bool))
        & ind["nivel"].notna()
        & ind["threshold"].notna()
    )

    n_len = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_arr = df["close"].values
    nivel_arr = ind["nivel"].values
    decision_arr = decision_signal.values
    hours_arr = df.index.hour.values

    in_position = False
    entry_i = None
    nivel_roto = None
    bars_held = 0

    def next_operable_index(start_i):
        # busca la primera barra >= start_i cuya hora no sea 0 (las de 00:00 no son operables para salir;
        # entrada se define siempre sobre 12/16/20 que ya son operables)
        j = start_i
        while j < n_len and hours_arr[j] == 0:
            j += 1
        return j

    i = 0
    while i < n_len:
        if not in_position:
            # señal de decision en barra i-1 dispara entrada en apertura de barra i
            if i > 0 and decision_arr[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                nivel_roto = nivel_arr[i - 1]
                bars_held = 0
        else:
            bars_held += 1
            # condicion (a): cierre de la barra actual vuelve por debajo del nivel -> salir en apertura de la siguiente
            invalid_close = close_arr[i] < nivel_roto
            hold_reached = bars_held >= hold

            if invalid_close or hold_reached:
                exit_candidate = i + 1
                if exit_candidate < n_len:
                    exit_i = next_operable_index(exit_candidate)
                    if exit_i < n_len:
                        exits.iloc[exit_i] = True
                        in_position = False
                        nivel_roto = None
                        bars_held = 0
                        # evitar reentrada en la misma barra de salida ya procesada
        i += 1

    # asegurar que no haya entradas mientras hay posicion abierta (una sola posicion a la vez)
    final_entries = pd.Series(False, index=df.index)
    final_exits = pd.Series(False, index=df.index)
    pos_open = False
    for idx in range(n_len):
        if entries.iloc[idx] and not pos_open:
            final_entries.iloc[idx] = True
            pos_open = True
        if exits.iloc[idx] and pos_open:
            final_exits.iloc[idx] = True
            pos_open = False

    return final_entries, final_exits