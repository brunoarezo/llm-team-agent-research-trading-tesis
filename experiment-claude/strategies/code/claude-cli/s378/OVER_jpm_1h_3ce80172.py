import pandas as pd
import numpy as np

PARAM_SPACE = {
    "cierre_percentil": (0.20, 0.45, "float"),
    "atr_lookback": (5, 20, "int"),
    "atr_mult": (1.2, 2.5, "float"),
    "hold_bars": (1, 3, "int"),
    "bars_per_day": (5, 9, "int"),
}


def _session_position(df, bars_per_day):
    # Posicion de la barra dentro del dia (0 = primera barra del dia)
    n = len(df)
    pos = np.arange(n) % bars_per_day
    return pd.Series(pos, index=df.index)


def _day_id(df, bars_per_day):
    n = len(df)
    day = np.arange(n) // bars_per_day
    return pd.Series(day, index=df.index)


def indicators(df, cierre_percentil, atr_lookback, atr_mult, hold_bars, bars_per_day):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    pos_in_day = _session_position(df, bars_per_day)
    day_id = _day_id(df, bars_per_day)

    # Rango acumulado del dia en curso usando SOLO barras ya cerradas (shift 1)
    # Para cada barra, el min/low y max/high de las barras previas del mismo dia.
    high_shift = high.shift(1)
    low_shift = low.shift(1)
    close_shift = close.shift(1)

    df_tmp = pd.DataFrame({
        "day": day_id,
        "high_s": high_shift,
        "low_s": low_shift,
        "close_s": close_shift,
    }, index=df.index)

    # Expanding min/max dentro de cada dia, usando datos ya desplazados (barras cerradas)
    grp = df_tmp.groupby("day")
    day_high_so_far = grp["high_s"].cummax()
    day_low_so_far = grp["low_s"].cummin()

    rango_dia = (day_high_so_far - day_low_so_far).replace(0, np.nan)
    # Percentil del ultimo cierre cerrado dentro del rango acumulado del dia
    cierre_pct_dia = (close_shift - day_low_so_far) / rango_dia

    # True range clasico sobre barras cerradas
    prev_close = close.shift(2)
    tr = pd.concat([
        (high.shift(1) - low.shift(1)),
        (high.shift(1) - prev_close).abs(),
        (low.shift(1) - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr_corto = tr.rolling(atr_lookback, min_periods=atr_lookback).mean()
    atr_mediana = atr_corto.rolling(120, min_periods=120).median()

    out = pd.DataFrame({
        "pos_in_day": pos_in_day,
        "day_id": day_id,
        "cierre_pct_dia": cierre_pct_dia,
        "atr_corto": atr_corto,
        "atr_mediana": atr_mediana,
        "day_low_so_far": day_low_so_far,
        "day_high_so_far": day_high_so_far,
    }, index=df.index)

    return out


def generate_signals(df, cierre_percentil, atr_lookback, atr_mult, hold_bars, bars_per_day):
    ind = indicators(df, cierre_percentil, atr_lookback, atr_mult, hold_bars, bars_per_day)

    n = len(df)
    pos_in_day = ind["pos_in_day"]

    # Barra de entrada: penultima barra de la sesion (pos_in_day == bars_per_day - 2),
    # y requiere al menos 6 barras del dia en curso ya cerradas (seguridad adicional)
    es_penultima = (pos_in_day == (bars_per_day - 2))
    suficientes_barras_dia = (pos_in_day >= (bars_per_day - 2))

    cierre_debil = ind["cierre_pct_dia"] <= cierre_percentil
    atr_no_extremo = ind["atr_corto"] <= (atr_mult * ind["atr_mediana"])

    cond_validas = (
        ind["cierre_pct_dia"].notna()
        & ind["atr_corto"].notna()
        & ind["atr_mediana"].notna()
    )

    entries_raw = (
        es_penultima
        & suficientes_barras_dia
        & cierre_debil
        & atr_no_extremo
        & cond_validas
    )

    entries = entries_raw.copy()
    entries.iloc[:] = False

    exits = pd.Series(False, index=df.index)

    # Simular hold: entrar en la penultima barra, salir hold_bars barras despues
    # (captura la apertura del dia siguiente), con tope maximo de 4 barras abiertas.
    max_hold = min(hold_bars, 4)
    idx_positions = np.where(entries_raw.values)[0]

    open_until = -1  # indice hasta el cual hay posicion abierta (exclusivo de nueva entrada)
    for i in idx_positions:
        if i <= open_until:
            continue  # evitar solapar posiciones
        entries.iloc[i] = True
        exit_idx = min(i + max_hold, n - 1)
        exits.iloc[exit_idx] = True
        open_until = exit_idx

    return entries, exits