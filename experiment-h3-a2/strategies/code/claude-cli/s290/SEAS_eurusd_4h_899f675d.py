import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_cesion": (0.3, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, atr_n):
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
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def _weekly_ref_close(df):
    # Retorno acumulado desde el cierre del viernes previo, usando solo
    # informacion ya conocida (shift(1) sobre el marcador de referencia).
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)  # lunes=0 ... domingo=6

    # Identificar la ultima barra cerrada de cada viernes (dayofweek == 4).
    is_friday = dow == 4
    friday_close = df["close"].where(is_friday)
    # Propagar hacia adelante el ultimo cierre de viernes conocido, usando
    # solo barras pasadas (ffill no mira al futuro).
    last_friday_close = friday_close.ffill()
    # Retraso de una barra para evitar usar el cierre de la barra actual
    # como referencia cuando la barra actual es justamente la del viernes.
    ref_close = last_friday_close.shift(1)
    return ref_close


def indicators(df, umbral_cesion, atr_n, hold_bars, stop_atr):
    atr = _atr(df, atr_n)
    atr_prev = atr.shift(1)

    ref_close = _weekly_ref_close(df)
    ret_since_friday = df["close"] - ref_close

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_target_day = dow.isin([2, 3])  # miercoles=2, jueves=3

    hour = pd.Series(df.index.hour, index=df.index)
    hour_min = hour.groupby(df.index.date).transform("min")
    is_first_bar_of_day = hour == hour_min

    cesion_umbral = -umbral_cesion * atr_prev
    cesion_condicion = ret_since_friday < cesion_umbral

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["ref_close_prev_friday"] = ref_close
    out["ret_since_friday"] = ret_since_friday
    out["cesion_umbral"] = cesion_umbral
    out["is_target_day"] = is_target_day.astype(float)
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    out["cesion_condicion"] = cesion_condicion.astype(float)
    return out


def generate_signals(df, umbral_cesion, atr_n, hold_bars, stop_atr):
    ind = indicators(df, umbral_cesion, atr_n, hold_bars, stop_atr)

    entry_condition = (
        (ind["is_target_day"] == 1.0)
        & (ind["is_first_bar_of_day"] == 1.0)
        & (ind["cesion_condicion"] == 1.0)
        & ind["atr_prev"].notna()
        & ind["ref_close_prev_friday"].notna()
    )

    entries = entry_condition.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    atr_at_entry = ind["atr"]
    close = df["close"]
    low = df["low"]

    entry_idx_positions = np.flatnonzero(entries.to_numpy())

    # Para gestionar stop y tiempo maximo, se recorre cada entrada y se
    # determina la primera barra en la que se cumple el stop, o si no,
    # la barra de salida por tiempo. Solo se usa informacion desde la
    # barra de entrada en adelante (no anticipatoria).
    exit_positions = set()
    for pos in entry_idx_positions:
        entry_close = close.iloc[pos]
        entry_atr = atr_at_entry.iloc[pos]
        if pd.isna(entry_atr):
            continue
        stop_level = entry_close - stop_atr * entry_atr

        last_pos = min(pos + hold_bars, n - 1)
        exit_pos = last_pos
        for j in range(pos + 1, last_pos + 1):
            if low.iloc[j] <= stop_level:
                exit_pos = j
                break
        exit_positions.add(exit_pos)

    if exit_positions:
        exits.iloc[list(exit_positions)] = True

    return entries, exits