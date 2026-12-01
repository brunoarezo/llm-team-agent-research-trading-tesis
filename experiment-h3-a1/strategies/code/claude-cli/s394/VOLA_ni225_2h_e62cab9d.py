import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_vol": (10, 80, "int"),
    "ventana_pct": (60, 600, "int"),
    "percentil_q": (10, 50, "float"),
    "hold_max": (3, 40, "int"),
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


def indicators(df, ventana_vol, ventana_pct, percentil_q, hold_max):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(ventana_vol).mean()

    log_ret = np.log(close / close.shift(1))
    sd = log_ret.rolling(ventana_vol).std()
    sd_price = sd * close.shift(1)

    q = atr / sd_price
    q = q.replace([np.inf, -np.inf], np.nan)

    # Solo información hasta t-1 disponible en el momento de decidir la barra t:
    # usamos q desplazado una barra para evaluar la condición en la barra actual.
    q_prev = q.shift(1)

    q_pctile = q_prev.rolling(ventana_pct).apply(
        lambda x: (x < x.iloc[-1]).mean() * 100.0 if not np.isnan(x.iloc[-1]) else np.nan,
        raw=False,
    )
    q_median = q_prev.rolling(ventana_pct).median()

    close_up_prev = close.shift(1) > close.shift(2)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "sd_price": sd_price,
            "q": q,
            "q_prev": q_prev,
            "q_pctile": q_pctile,
            "q_median": q_median,
            "close_up_prev": close_up_prev.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana_vol, ventana_pct, percentil_q, hold_max):
    ind = indicators(df, ventana_vol, ventana_pct, percentil_q, hold_max)

    q = ind["q"]
    q_prev = ind["q_prev"]
    q_pctile = ind["q_pctile"]
    q_median = ind["q_median"]
    close_up_prev = ind["close_up_prev"] > 0.5

    entry_cond = (q_pctile < percentil_q) & close_up_prev & q_prev.notna() & q_pctile.notna()

    exit_normalized = q >= q_median

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = entry_cond.values
    exit_norm_vals = exit_normalized.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if bool(exit_norm_vals[i]) or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        else:
            if bool(entry_vals[i]):
                entries_arr[i] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits