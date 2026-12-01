import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "dia_objetivo": (1, 2, "int"),
    "ultimas_n": (4, 16, "int"),
    "umbral_atr": (0.5, 2.0, "float"),
    "hold_bars": (4, 24, "int"),
}


def indicators(df, hora_entrada, dia_objetivo, ultimas_n, umbral_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()
    atr_rel = atr20 / close

    hour = df.index.hour
    dow = df.index.dayofweek  # lunes=0 ... domingo=6

    is_target_hour = pd.Series(hour == hora_entrada, index=df.index)
    is_target_dow = pd.Series(np.isin(dow, [1, 2]) if dia_objetivo is None else (dow == dia_objetivo),
                               index=df.index)

    # retorno acumulado desde el cierre de la barra de hora_entrada del día anterior
    # hasta el cierre actual: aproximado buscando, para cada barra, el close de la
    # barra con la misma hora del día calendario anterior.
    bars_per_day = int(round(24 * 60 / 15))
    ret_vs_prev_day = close / close.shift(bars_per_day) - 1.0

    drop_n = close / close.shift(ultimas_n) - 1.0
    rolling_max_prev = high.shift(1).rolling(ultimas_n, min_periods=ultimas_n).max()

    out = pd.DataFrame(index=df.index)
    out["atr_rel"] = atr_rel
    out["ret_vs_prev_day"] = ret_vs_prev_day
    out["drop_n"] = drop_n
    out["is_target_hour"] = is_target_hour
    out["is_target_dow"] = is_target_dow
    out["rolling_max_prev"] = rolling_max_prev
    out["threshold"] = -umbral_atr * atr_rel
    return out


def generate_signals(df, hora_entrada, dia_objetivo, ultimas_n, umbral_atr, hold_bars):
    ind = indicators(df, hora_entrada, dia_objetivo, ultimas_n, umbral_atr, hold_bars)

    close = df["close"]
    high = df["high"]

    cond_hour = ind["is_target_hour"]
    cond_dow = ind["is_target_dow"]
    cond_ret_neg = ind["ret_vs_prev_day"] < 0
    cond_drop = ind["drop_n"] < ind["threshold"]

    raw_signal = cond_hour & cond_dow & cond_ret_neg & cond_drop
    # Todas las magnitudes usan barras ya cerradas; se desplaza un período
    # adicional antes de disparar la entrada en la apertura de la barra siguiente.
    entries = raw_signal.shift(1).fillna(False).astype(bool)

    rolling_max_prev = ind["rolling_max_prev"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    max_vals = rolling_max_prev.to_numpy()

    for i in entry_idx:
        target_time_idx = i + hold_bars
        max_ref = max_vals[i]
        exit_pos = None
        if not np.isnan(max_ref):
            j_start = i + 1
            j_end = min(target_time_idx, n - 1)
            if j_start <= j_end:
                segment = high_vals[j_start:j_end + 1]
                breach = np.flatnonzero(segment > max_ref)
                if breach.size > 0:
                    exit_pos = j_start + breach[0]
        if exit_pos is None:
            exit_pos = min(target_time_idx, n - 1)
        exits.iloc[exit_pos] = True

    return entries, exits