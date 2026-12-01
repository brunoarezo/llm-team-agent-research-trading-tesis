import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (0, 2, "int"),      # índice de barra intradía (0,1,2) donde arranca el bloque asiático
    "hold_bars": (2, 4, "int"),         # nº de barras de 2h que dura el bloque asiático
    "k_atr": (1.0, 4.0, "float"),       # múltiplo de ATR para el stop de protección
    "atr_n": (5, 30, "int"),            # nº de barras para el ATR
}


def _session_bar_index(df):
    # Índice de barra dentro de cada día hábil (0,1,2,... según nº de barras de 2h por día)
    day = df.index.normalize()
    idx = pd.Series(np.arange(len(df)), index=df.index)
    session_pos = idx.groupby(day).transform(lambda s: s - s.iloc[0])
    return session_pos


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, hora_entrada, hold_bars, k_atr, atr_n):
    out = pd.DataFrame(index=df.index)
    out["session_bar_index"] = _session_bar_index(df)
    out["is_entry_bar"] = (out["session_bar_index"] == hora_entrada).astype(int)
    out["atr"] = _atr(df, atr_n)
    out["stop_level"] = df["close"] - k_atr * out["atr"]
    return out


def generate_signals(df, hora_entrada, hold_bars, k_atr, atr_n):
    n = len(df)
    session_pos = _session_bar_index(df)
    atr = _atr(df, atr_n)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_entry_bar = (session_pos == hora_entrada).values
    entries[:] = is_entry_bar

    entries_arr = entries.values
    exits_arr = np.zeros(n, dtype=bool)

    close = df["close"].values
    atr_vals = atr.values

    i = 0
    while i < n:
        if entries_arr[i]:
            entry_price = close[i]
            atr_at_entry = atr_vals[i]
            stop_triggered = False
            j = i + 1
            planned_exit = min(i + hold_bars, n - 1)
            # recorrer barras posteriores hasta la salida planificada,
            # comprobando stop en cada cierre intermedio ya conocido
            while j <= planned_exit:
                if not stop_triggered and not np.isnan(atr_at_entry):
                    stop_level = entry_price - k_atr * atr_at_entry
                    if close[j - 1] < stop_level:
                        # el cierre de la barra j-1 (ya cerrada) rompió el stop
                        # -> se sale en la barra siguiente disponible (j), si existe
                        stop_triggered = True
                        if j <= planned_exit:
                            exits_arr[j] = True
                            break
                if j == planned_exit:
                    exits_arr[j] = True
                    break
                j += 1
            i = j if j > i else i + 1
        else:
            i += 1

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits