import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.3, 2.2, "float"),
    "t": (1.0, 3.0, "float"),
    "s": (1.0, 3.2, "float"),
}


def indicators(df, k, t, s):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    is16 = hour == 16
    close_at_16 = close.where(is16)
    # Propaga SOLO hacia adelante (causal): el ultimo cierre de 16:00 visto
    # hasta el momento, nunca un valor futuro.
    last_close_16 = close_at_16.ffill()

    block_move = close - last_close_16
    threshold = -k * atr14

    out = pd.DataFrame(
        {
            "atr14": atr14,
            "last_close_16": last_close_16,
            "block_move": block_move,
            "threshold": threshold,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, t, s):
    ind = indicators(df, k, t, s)

    close = df["close"].to_numpy()
    atr14 = ind["atr14"].to_numpy()
    block_move = ind["block_move"].to_numpy()
    hour = ind["hour"].to_numpy()
    day_id = np.array(df.index.date)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_close = 0.0
    entry_atr = 0.0
    entry_bar_idx = -1
    entry_day = None

    for i in range(n):
        h = hour[i]
        d = day_id[i]

        if in_position:
            # GUARDA DE MEDIANOCHE: la barra de las 00:00 nunca decide ni
            # ejecuta; cualquier cierre que caiga ahi se difiere a la
            # siguiente barra operable.
            if h != 0:
                exit_now = False
                c = close[i]
                if c >= entry_close + t * entry_atr:
                    exit_now = True
                elif c <= entry_close - s * entry_atr:
                    exit_now = True
                elif h == 16 and d == entry_day:
                    # tope: cierre de la propia sesion de contado aleman
                    # del mismo dia de broker (como maximo 3 barras).
                    exit_now = True

                if exit_now:
                    exits[i] = True
                    in_position = False
        else:
            if h == 4:
                a = atr14[i]
                bm = block_move[i]
                if (
                    not np.isnan(a)
                    and a > 0
                    and not np.isnan(bm)
                    and bm <= -k * a
                ):
                    entries[i] = True
                    in_position = True
                    entry_close = close[i]
                    entry_atr = a
                    entry_bar_idx = i
                    entry_day = d

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s