import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (5, 10, "int"),
    "hold_bars": (1, 6, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "atr_n": (5, 30, "int"),
    "excluir_lunes": (0, 1, "int"),
}


def indicators(df, hora_entrada, hold_bars, stop_atr, atr_n, excluir_lunes):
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

    atr = tr.rolling(window=int(atr_n), min_periods=int(atr_n)).mean()

    hora_utc = df.index.hour
    dia_semana = df.index.dayofweek  # 0 = lunes

    es_hora_entrada = pd.Series(hora_utc == int(hora_entrada), index=df.index)
    excluir_lunes_flag = bool(excluir_lunes)
    es_dia_valido = pd.Series(True, index=df.index)
    if excluir_lunes_flag:
        es_dia_valido = pd.Series(dia_semana != 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["hora_utc"] = hora_utc
    out["dia_semana"] = dia_semana
    out["es_hora_entrada"] = es_hora_entrada.astype(float)
    out["es_dia_valido"] = es_dia_valido.astype(float)
    return out


def generate_signals(df, hora_entrada, hold_bars, stop_atr, atr_n, excluir_lunes):
    ind = indicators(df, hora_entrada, hold_bars, stop_atr, atr_n, excluir_lunes)

    close = df["close"]
    n = len(df)

    entries = (ind["es_hora_entrada"] > 0) & (ind["es_dia_valido"] > 0) & ind["atr"].notna()
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    hold = int(hold_bars)
    stop_mult = float(stop_atr)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_arr = close.to_numpy()
    atr_arr = ind["atr"].to_numpy()

    exit_positions = set()

    for i in entry_idx:
        entry_price = close_arr[i]
        entry_atr = atr_arr[i]
        if np.isnan(entry_atr):
            continue
        stop_level = entry_price - stop_mult * entry_atr

        time_exit_pos = i + hold
        if time_exit_pos >= n:
            time_exit_pos = n - 1

        exit_pos = time_exit_pos
        for j in range(i + 1, min(i + hold, n - 1) + 1):
            if close_arr[j] < stop_level:
                exit_pos = j
                break

        exit_positions.add(exit_pos)

    if exit_positions:
        exits.iloc[sorted(exit_positions)] = True

    return entries, exits