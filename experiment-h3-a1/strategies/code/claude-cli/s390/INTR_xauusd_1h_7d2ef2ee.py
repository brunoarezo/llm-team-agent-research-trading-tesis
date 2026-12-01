import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (12, 16, "int"),
    "ma_bars": (10, 60, "int"),
    "hold_bars": (3, 15, "int"),
    "dias_min": (1, 3, "int"),
}


def indicators(df, hora_entrada, ma_bars, hold_bars, dias_min):
    close = df["close"]
    ma_close = close.rolling(window=ma_bars, min_periods=ma_bars).mean()
    sesgo_alcista = close - ma_close

    idx = df.index
    hora = pd.Series(idx.hour, index=idx)
    dow = pd.Series(idx.dayofweek, index=idx)  # 0=lunes ... 6=domingo

    out = pd.DataFrame(index=df.index)
    out["ma_close"] = ma_close
    out["sesgo_alcista"] = sesgo_alcista
    out["hora"] = hora
    out["dow"] = dow
    return out


def generate_signals(df, hora_entrada, ma_bars, hold_bars, dias_min):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, hora_entrada, ma_bars, hold_bars, dias_min)
    sesgo_alcista = ind["sesgo_alcista"]
    hora = ind["hora"]
    dow = ind["dow"]

    # dias_min=1 -> {martes}; 2 -> {martes,miercoles}; 3 -> {martes,miercoles,jueves}
    dias_validos = [1, 2, 3][:dias_min]

    es_hora_entrada = hora == hora_entrada
    es_dia_valido = dow.isin(dias_validos)
    sesgo_valido = sesgo_alcista > 0

    entries = es_hora_entrada & es_dia_valido & sesgo_valido
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    low_vals = low.to_numpy()

    for i in entry_idx:
        entry_low = low_vals[i]
        limite = min(i + hold_bars, n - 1)
        exit_pos = limite  # salida por tiempo, por defecto

        for j in range(i + 1, limite + 1):
            if close_vals[j] < entry_low:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits