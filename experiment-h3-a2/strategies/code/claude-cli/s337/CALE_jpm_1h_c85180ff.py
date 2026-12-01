import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 8, "int"),            # barras finales del viernes para medir debilitamiento acumulado
    "n": (1, 6, "int"),            # barra de salida "normal" en la sesion siguiente (lunes)
    "atr_period": (5, 30, "int"),  # periodo del ATR
    "atr_mult": (0.5, 4.0, "float"),  # umbral de toma de ganancias en multiplos de ATR
    "hold_max": (3, 30, "int"),    # tope maximo de barras en posicion (por si el lunes es festivo)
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


def indicators(df, k, n, atr_period, atr_mult, hold_max):
    close = df["close"]

    bar_return = close.pct_change()
    cum_return_k = close / close.shift(k) - 1.0

    tr = _true_range(df)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    dow = df.index.dayofweek
    hour = df.index.hour

    # Ultima barra de la sesion regular del viernes: horario de cierre conocido
    # de antemano (no depende de barras futuras), no se usa shift(-n).
    is_friday_close_bar = pd.Series(
        (dow == 4) & (hour >= 15), index=df.index
    ).astype(float)

    out = pd.DataFrame(
        {
            "bar_return": bar_return,
            "cum_return_k": cum_return_k,
            "atr": atr,
            "is_friday_close_bar": is_friday_close_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, n, atr_period, atr_mult, hold_max):
    ind = indicators(df, k, n, atr_period, atr_mult, hold_max)
    close = df["close"].values
    atr = ind["atr"].values
    bar_return = ind["bar_return"].values
    cum_return_k = ind["cum_return_k"].values
    is_friday_close = ind["is_friday_close_bar"].values.astype(bool)

    length = len(df)
    entries = np.zeros(length, dtype=bool)
    exits = np.zeros(length, dtype=bool)

    n_eff = max(1, min(n, hold_max))

    raw_signal = (
        is_friday_close
        & (bar_return < 0.0)
        & (cum_return_k < 0.0)
        & ~np.isnan(atr)
        & ~np.isnan(cum_return_k)
    )

    in_position = False
    exit_pos = -1

    for i in range(length):
        if in_position:
            if i >= exit_pos:
                exits[i] = True
                in_position = False
            continue

        if raw_signal[i]:
            entry_price = close[i]
            entry_atr = atr[i]
            if not np.isfinite(entry_atr) or entry_atr <= 0:
                continue

            entries[i] = True
            target_hit_pos = None
            scan_end = min(i + hold_max, length - 1)
            for j in range(i + 1, scan_end + 1):
                if (close[j] - entry_price) >= atr_mult * entry_atr:
                    target_hit_pos = j
                    break

            normal_exit_pos = min(i + n_eff, length - 1)
            hold_max_pos = min(i + hold_max, length - 1)

            if target_hit_pos is not None:
                exit_pos = min(target_hit_pos, normal_exit_pos, hold_max_pos)
            else:
                exit_pos = min(normal_exit_pos, hold_max_pos)

            if exit_pos <= i:
                exit_pos = min(i + 1, length - 1)

            in_position = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s