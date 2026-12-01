import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_len": (8, 30, "int"),
    "atr_stop": (1.0, 3.0, "float"),
}


def indicators(df, don_len, atr_stop):
    low = df["low"]
    high = df["high"]
    close = df["close"]

    # minimo de las don_len barras CERRADAS anteriores (excluye la barra actual)
    rolling_min_prev = low.shift(1).rolling(window=don_len, min_periods=don_len).min()

    # ATR(100) constante, no parametro
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr100 = tr.rolling(window=100, min_periods=100).mean()

    sweep = (low < rolling_min_prev) & (close > rolling_min_prev)

    out = pd.DataFrame(index=df.index)
    out["rolling_min_prev"] = rolling_min_prev
    out["atr100"] = atr100
    out["sweep"] = sweep
    out["close"] = close
    return out


def generate_signals(df, don_len, atr_stop):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    ind = indicators(df, don_len, atr_stop)
    rolling_min_prev = ind["rolling_min_prev"]
    atr100 = ind["atr100"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sweep = (low < rolling_min_prev) & (close > rolling_min_prev)

    # c_prev: cierre inmediatamente anterior a la PRIMERA barra que perfora el minimo.
    # Se fija en la primera perforacion de una racha y no se reescribe si la
    # perforacion continua en barras consecutivas inmediatamente siguientes.
    prev_close_shift = close.shift(1)
    is_breach = low < rolling_min_prev  # perforacion intrabarra (sin exigir recuperacion)
    is_breach_prev = is_breach.shift(1).fillna(False)
    is_first_breach = is_breach & (~is_breach_prev)

    c_prev_at_first = pd.Series(np.nan, index=df.index)
    c_prev_at_first[is_first_breach] = prev_close_shift[is_first_breach]
    # propagar el c_prev fijado en la primera barra de la racha hacia las
    # barras siguientes de la misma racha de perforacion continua
    c_prev_running = c_prev_at_first.copy()
    for i in range(1, n):
        if pd.isna(c_prev_running.iat[i]) and is_breach.iat[i] and is_breach_prev.iat[i]:
            c_prev_running.iat[i] = c_prev_running.iat[i - 1]

    valid_signal = (
        sweep
        & (close < c_prev_running)
        & c_prev_running.notna()
        & rolling_min_prev.notna()
    )

    position_open = False
    entry_c_prev = np.nan
    max_close_since_entry = np.nan

    # indices donde se ejecuta la señal de entrada (barra siguiente al cierre de la senal)
    for i in range(1, n):
        if not position_open:
            prev_i = i - 1
            if valid_signal.iat[prev_i]:
                entries.iat[i] = True
                position_open = True
                entry_c_prev = c_prev_running.iat[prev_i]
                max_close_since_entry = close.iat[i]
        else:
            # actualizar maximo cierre desde la entrada (incluye la barra actual)
            if close.iat[i] > max_close_since_entry:
                max_close_since_entry = close.iat[i]

            atr_val = atr100.iat[i]
            hit_target = close.iat[i] >= entry_c_prev
            hit_stop = False
            if not np.isnan(atr_val):
                hit_stop = close.iat[i] <= (max_close_since_entry - atr_stop * atr_val)

            if hit_target or hit_stop:
                exits.iat[i] = True
                position_open = False
                entry_c_prev = np.nan
                max_close_since_entry = np.nan

    return entries, exits