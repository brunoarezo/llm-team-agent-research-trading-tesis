import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corto": (5, 20, "int"),
    "n_largo": (20, 80, "int"),
    "n_atr": (5, 30, "int"),
    "umbral_mom": (0.0, 3.0, "float"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, n_corto, n_largo, n_atr, umbral_mom, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    ret_corto = close - close.shift(n_corto)
    ret_largo = close - close.shift(n_largo)

    atr_safe = atr.replace(0.0, np.nan)
    mom_norm = ret_corto / atr_safe

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret_corto": ret_corto,
            "ret_largo": ret_largo,
            "mom_norm": mom_norm,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_corto, n_largo, n_atr, umbral_mom, stop_atr):
    ind = indicators(df, n_corto, n_largo, n_atr, umbral_mom, stop_atr)

    raw_entry = (
        (ind["ret_corto"] > 0)
        & (ind["ret_largo"] > 0)
        & (ind["mom_norm"] > umbral_mom)
    ).fillna(False)

    # Se leen los valores a arrays numpy solo para lectura; nunca se
    # escribe sobre ellos, evitando el error de "read-only" al mutar
    # vistas devueltas por pandas. La salida se construye en listas
    # nuevas de Python.
    close_vals = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    ret_corto_vals = ind["ret_corto"].to_numpy()
    entry_signal_vals = raw_entry.to_numpy()

    n = len(df)
    entries_list = [False] * n
    exits_list = [False] * n

    in_position = False
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            rc = ret_corto_vals[i]
            c = close_vals[i]
            exit_now = False
            if not np.isnan(rc) and rc < 0:
                exit_now = True
            if c < stop_level:
                exit_now = True
            if exit_now:
                exits_list[i] = True
                in_position = False
                stop_level = -np.inf
        else:
            if entry_signal_vals[i]:
                a = atr_vals[i]
                if not np.isnan(a):
                    entries_list[i] = True
                    in_position = True
                    entry_close = close_vals[i]
                    stop_level = entry_close - stop_atr * a

    entries = pd.Series(entries_list, index=df.index, dtype=bool)
    exits = pd.Series(exits_list, index=df.index, dtype=bool)
    return entries, exits