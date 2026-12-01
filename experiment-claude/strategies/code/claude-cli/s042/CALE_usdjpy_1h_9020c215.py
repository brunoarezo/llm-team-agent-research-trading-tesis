import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 10, "int"),
    "dias_activos_mask": (1, 31, "int"),
    "ma_periodo": (10, 60, "int"),
    "hold_bars": (1, 8, "int"),
}


def _dias_activos(mask):
    dias = []
    for i in range(5):
        if (mask >> i) & 1:
            dias.append(i)
    if len(dias) == 0:
        dias = [0]
    return set(dias)


def indicators(df, hora_entrada, dias_activos_mask, ma_periodo, hold_bars):
    close = df["close"]
    ma = close.rolling(window=ma_periodo, min_periods=ma_periodo).mean()

    idx = df.index
    hora = pd.Series(idx.hour, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)

    dias = _dias_activos(dias_activos_mask)
    dia_activo = dow.isin(dias).astype(int)
    ventana_horaria = (hora == hora_entrada).astype(int)

    close_prev = close.shift(1)
    tendencia_alcista = (close_prev > ma).astype(int)

    out = pd.DataFrame(index=idx)
    out["ma"] = ma
    out["close_prev"] = close_prev
    out["dow"] = dow
    out["hora"] = hora
    out["dia_activo"] = dia_activo
    out["ventana_horaria"] = ventana_horaria
    out["tendencia_alcista"] = tendencia_alcista
    return out


def generate_signals(df, hora_entrada, dias_activos_mask, ma_periodo, hold_bars):
    close = df["close"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, hora_entrada, dias_activos_mask, ma_periodo, hold_bars)

    entry_condition = (
        (ind["ventana_horaria"] == 1)
        & (ind["dia_activo"] == 1)
        & (ind["tendencia_alcista"] == 1)
    ).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_low = np.nan
    bars_in_trade = 0
    in_position = False

    entry_condition_arr = entry_condition.values
    close_arr = close.values
    low_arr = low.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            time_exit = bars_in_trade >= hold_bars
            stop_exit = close_arr[i] < entry_low
            if time_exit or stop_exit:
                exits.iloc[i] = True
                in_position = False
                entry_low = np.nan
                bars_in_trade = 0
            continue

        if entry_condition_arr[i]:
            entries.iloc[i] = True
            in_position = True
            entry_low = low_arr[i]
            bars_in_trade = 0

    return entries, exits