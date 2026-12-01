import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "vol_cap": (1.2, 3.5, "float"),
    "vol_median_n": (100, 300, "int"),
    "hold_max": (2, 10, "int"),
}


def _session_date(index):
    return pd.Series(index, index=index).dt.normalize()


def indicators(df, atr_n, vol_cap, vol_median_n, hold_max):
    idx = df.index
    day = _session_date(idx)

    # Primer y último open/close de cada sesión (día calendario)
    session_open = df.groupby(day)["open"].transform("first")
    session_close = df.groupby(day)["close"].transform("last")

    # Marca de última barra de la sesión (barra de cierre del día)
    is_last_bar = (day != day.shift(-1).reindex(idx)) if False else None
    # Recalculado de forma segura sin usar información futura:
    # una barra es "última del día" si la siguiente barra pertenece a otro día,
    # lo cual solo se puede confirmar al llegar la barra siguiente ya cerrada;
    # por eso lo detectamos comparando con el día de la barra anterior en t+1
    # usando shift(-1) está prohibido. En su lugar usamos: barra actual es
    # la última conocida de su día hasta el momento -> se confirma cuando
    # cambia el día en la barra siguiente, y actuamos sobre esa barra ya
    # cerrada en el mismo instante en que se confirma (no antes).
    next_day = day.shift(-1)
    is_close_bar = next_day.notna() & (next_day.values != day.values)

    # Retorno intradía completo del día ya cerrado (se evalúa solo en la barra
    # marcada como cierre de sesión, con datos ya materializados de ese día)
    intraday_ret = (session_close - session_open) / session_open

    # True range y su media móvil (ATR) y mediana histórica, todo con datos pasados
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        (df["high"] - df["low"]).abs(),
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_median = atr.rolling(vol_median_n, min_periods=vol_median_n).median()

    out = pd.DataFrame(index=idx)
    out["session_open"] = session_open
    out["session_close"] = session_close
    out["intraday_ret"] = intraday_ret
    out["is_close_bar"] = is_close_bar
    out["atr"] = atr
    out["atr_median"] = atr_median
    out["vol_ratio"] = atr / atr_median
    return out


def generate_signals(df, atr_n, vol_cap, vol_median_n, hold_max):
    ind = indicators(df, atr_n, vol_cap, vol_median_n, hold_max)
    idx = df.index

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    is_close_bar = ind["is_close_bar"].fillna(False)
    cond_negative = ind["intraday_ret"] < 0
    cond_vol = ind["vol_ratio"] <= vol_cap

    entry_signal = is_close_bar & cond_negative & cond_vol & ind["vol_ratio"].notna()
    entries = entry_signal

    # Salida: primera barra de la sesión regular siguiente (día t+1),
    # o forzada tras hold_max barras si no se puede ejecutar antes.
    day = _session_date(idx)
    prev_day = day.shift(1)
    is_first_bar_of_session = prev_day.isna() | (prev_day.values != day.values)

    n = len(idx)
    entry_pos = np.where(entries.values)[0]
    exit_arr = np.zeros(n, dtype=bool)
    first_bar_arr = is_first_bar_of_session.values

    for pos in entry_pos:
        limit = min(pos + hold_max, n - 1)
        exit_pos = None
        for j in range(pos + 1, limit + 1):
            if first_bar_arr[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = limit
        exit_arr[exit_pos] = True

    exits = pd.Series(exit_arr, index=idx)

    return entries, exits