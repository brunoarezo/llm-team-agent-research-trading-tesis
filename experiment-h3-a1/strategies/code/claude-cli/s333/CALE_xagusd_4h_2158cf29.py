import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),        # 0=lunes ... 4=viernes
    "hold_bars": (3, 12, "int"),        # barras de 4h a mantener (aprox 0.5 a 2 dias)
    "objetivo_pct": (0.4, 2.5, "float"),# retorno acumulado objetivo (%) para salida anticipada
}


def _prev_day_return(df):
    """
    Retorno del dia calendario previo, calculado SOLO con barras ya cerradas
    de ese dia previo (first->last close del dia anterior completo).
    Se alinea a cada fila por fecha (normalizada), sin usar datos del dia
    actual ni de barras futuras.
    """
    day_key = df.index.normalize()
    daily = df.groupby(day_key)["close"].agg(["first", "last"])
    daily_ret = daily["last"] / daily["first"] - 1.0
    # shift(1): el retorno asignado a un dia es el del dia CALENDARIO anterior,
    # tomado de una serie ya agregada (no de barras futuras dentro del dia).
    prev_day_ret = daily_ret.shift(1)
    return day_key.map(prev_day_ret)


def indicators(df, dia_semana, hold_bars, objetivo_pct):
    out = pd.DataFrame(index=df.index)

    out["weekday"] = df.index.dayofweek

    prev_ret = _prev_day_return(df)
    out["prev_day_return"] = pd.Series(prev_ret, index=df.index)

    # marca la primera barra de cada dia (ancla estructural, sin hora libre)
    day_key = df.index.normalize()
    out["is_first_bar_of_day"] = pd.Series(day_key).ne(pd.Series(day_key).shift(1)).values

    # retorno acumulado desde la barra actual hacia adelante NO se calcula aqui
    # (se evalua barra a barra en generate_signals usando solo close pasado/actual)
    out["objetivo_pct"] = objetivo_pct
    out["hold_bars"] = hold_bars

    return out


def generate_signals(df, dia_semana, hold_bars, objetivo_pct):
    ind = indicators(df, dia_semana, hold_bars, objetivo_pct)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_target_day = ind["weekday"] == dia_semana
    is_first_bar = ind["is_first_bar_of_day"]
    prev_neg = ind["prev_day_return"] < 0

    entry_mask = (is_target_day & is_first_bar & prev_neg).fillna(False)
    entries = entry_mask

    close = df["close"].values
    entry_idx = np.flatnonzero(entry_mask.values)

    objetivo = objetivo_pct / 100.0
    exit_arr = np.zeros(n, dtype=bool)

    for i in entry_idx:
        entry_price = close[i]
        exit_i = min(i + hold_bars, n - 1)
        found_early = False
        for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
            ret = close[j] / entry_price - 1.0
            if ret >= objetivo:
                exit_i = j
                found_early = True
                break
        exit_arr[exit_i] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits