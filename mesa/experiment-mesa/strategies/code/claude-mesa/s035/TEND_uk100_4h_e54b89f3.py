import numpy as np
import pandas as pd
import math

# ---------------------------------------------------------------------------
# FTSE 100 4h: momentum de la semana de contado de Londres,
# anclado al cierre de la barra de hora 16 y ejecutado en la apertura del contado
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "k_week": (-1.0, 2.0, "float"),
    "k_stop": (0.5, 4.0, "float"),
    "hold_max": (6, 48, "int"),
}


def _atr20(df):
    """ATR(20) clasico (SMA de True Range), sin usar informacion futura."""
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
    atr = tr.rolling(window=20, min_periods=20).mean()
    return atr


def _week_momentum(df):
    """
    C16(1): cierre de la ultima barra de hora 16 (broker) ya cerrada.
    C16(6): cierre de la barra de hora 16 de 6 jornadas de broker antes.
    W = log(C16(1) / C16(6))  -> retorno semanal de contado de Londres.
    """
    close = df["close"]
    hours = df.index.hour

    h16_mask = hours == 16
    h16_close = close.where(h16_mask)
    h16_only = h16_close.dropna()  # serie "rala" solo con cierres de hora 16

    c16_1_sparse = h16_only
    c16_6_sparse = h16_only.shift(5)  # 6 jornadas atras (contando la actual como 1)

    C16_1 = c16_1_sparse.reindex(df.index).ffill()
    C16_6 = c16_6_sparse.reindex(df.index).ffill()

    with np.errstate(divide="ignore", invalid="ignore"):
        W = np.log(C16_1 / C16_6)
    W = W.replace([np.inf, -np.inf], np.nan)
    return W


def indicators(df, k_week, k_stop, hold_max):
    close = df["close"]

    atr = _atr20(df)
    atrpct = atr / close

    W = _week_momentum(df)
    denom = atrpct * math.sqrt(30.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        W_n = W / denom
    W_n = W_n.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atrpct": atrpct,
            "W": W,
            "W_n": W_n,
            "k_week_level": pd.Series(k_week, index=df.index),
            "stop_distance": atr * k_stop,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_week, k_stop, hold_max):
    ind = indicators(df, k_week, k_stop, hold_max)

    n = len(df)
    hours = df.index.hour.to_numpy()
    open_ = df["open"].to_numpy()
    low = df["low"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    wn_vals = ind["W_n"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # hold_max solo admite multiplos de 6 (para que la liquidacion caiga
    # siempre en la misma hora de broker que la entrada, nunca en la 00:00).
    hold_max_i = int(round(hold_max / 6.0)) * 6
    hold_max_i = max(6, hold_max_i)

    in_position = False
    entry_pos = -1
    stop_price = np.nan
    exit_hold_pos = -1

    for i in range(n):
        h = hours[i]

        if in_position:
            # (b) Invalidacion por stop estatico, evaluada sobre el low de
            # cada barra desde la propia barra de entrada en adelante.
            if i >= entry_pos and not np.isnan(stop_price) and low[i] <= stop_price:
                exits[i] = True
                in_position = False
                continue

            # (a) Perdida del momento: se evalua al cierre de la barra de
            # hora 08 de cada dia de broker.
            if h == 8 and not np.isnan(wn_vals[i]) and wn_vals[i] < 0:
                exits[i] = True
                in_position = False
                continue

            # (c) Tope de tenencia: liquidacion en la barra hold_max barras
            # despues de la barra de entrada -> se marca la senal un paso
            # antes, para que la ejecucion (apertura de la barra siguiente)
            # caiga exactamente en esa barra.
            if i == exit_hold_pos:
                exits[i] = True
                in_position = False
                continue
        else:
            # Entrada: condicion evaluada al cierre de la barra de hora 08.
            if h == 8 and not np.isnan(wn_vals[i]) and wn_vals[i] >= k_week:
                if i + 1 < n:
                    entries[i] = True
                    fill_pos = i + 1  # barra de hora 12 (apertura del contado)
                    entry_price = open_[fill_pos]
                    entry_atr = atr_vals[fill_pos]
                    if np.isnan(entry_atr):
                        entry_atr = atr_vals[i]
                    stop_price = entry_price - k_stop * entry_atr
                    entry_pos = fill_pos
                    exit_hold_pos = entry_pos + hold_max_i - 1
                    in_position = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s