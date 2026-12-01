import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_rollover": (18, 23, "int"),
    "k_ventana": (2, 12, "int"),
    "umbral_ret": (0.0005, 0.005, "float"),
    "hold_bars": (2, 12, "int"),
    "take_atr": (0.5, 3.0, "float"),
}


def indicators(df, hora_rollover, k_ventana, umbral_ret, hold_bars, take_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    hour = df.index.hour
    dow = df.index.dayofweek  # miercoles = 2

    # retorno acumulado de las k barras previas, calculado con datos ya cerrados
    ret_pre = close.shift(1) / close.shift(1 + k_ventana) - 1.0

    # ATR(14) clasico, medido en la barra previa a la entrada
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean().shift(1)

    es_rollover_miercoles = (dow == 2) & (hour == hora_rollover)

    out = pd.DataFrame(index=df.index)
    out["ret_pre_rollover"] = ret_pre
    out["atr14"] = atr14
    out["es_rollover_miercoles"] = es_rollover_miercoles.astype(int)
    out["umbral_ret"] = umbral_ret
    out["take_atr"] = take_atr
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, hora_rollover, k_ventana, umbral_ret, hold_bars, take_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    n = len(df)

    hour = df.index.hour
    dow = df.index.dayofweek

    ret_pre = close.shift(1) / close.shift(1 + k_ventana) - 1.0

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean().shift(1)

    es_rollover_miercoles = (dow == 2) & (hour == hora_rollover)

    condicion_presion = ret_pre < -umbral_ret

    entries = (es_rollover_miercoles & condicion_presion).fillna(False)

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr14.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    i = 0
    while i < n:
        if entries_arr[i]:
            entry_price = close_arr[i]
            entry_atr = atr_arr[i]
            take_level = (
                entry_price + take_atr * entry_atr
                if not np.isnan(entry_atr)
                else np.inf
            )
            j = i + 1
            exit_idx = min(i + hold_bars, n - 1)
            hit = False
            while j <= exit_idx and j < n:
                if close_arr[j] >= take_level:
                    exits_arr[j] = True
                    hit = True
                    break
                j += 1
            if not hit:
                exits_arr[exit_idx] = True
            i = exit_idx + 1
        else:
            i += 1

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits