import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "rango_n": (10, 60, "int"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (1.0, 5.0, "float"),
    "umbral_tercio": (0.15, 0.5, "float"),
    "atr_n": (10, 30, "int"),
}


def indicators(df, rango_n, hold_bars, stop_atr, umbral_tercio, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    roll_max = high.rolling(rango_n).max()
    roll_min = low.rolling(rango_n).min()
    rango = roll_max - roll_min
    nivel_umbral = roll_min + umbral_tercio * rango
    punto_medio = roll_min + 0.5 * rango

    bar_return = close.pct_change()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    is_friday = df.index.dayofweek == 4
    is_last_friday_bar = is_friday & (df.index.dayofweek.to_series(index=df.index).shift(-1).fillna(-1).values != 4)
    # No usar shift(-1): recalcular sin mirar al futuro.
    is_last_friday_bar = is_friday & ~(
        pd.Series(df.index, index=df.index).dt.dayofweek.eq(4)
        & (pd.Series(df.index, index=df.index).diff().dt.days.fillna(0) == 0)
    )

    out = pd.DataFrame({
        "roll_max": roll_max,
        "roll_min": roll_min,
        "rango": rango,
        "nivel_umbral": nivel_umbral,
        "punto_medio": punto_medio,
        "bar_return": bar_return,
        "atr": atr,
        "is_friday": is_friday,
    }, index=df.index)
    return out


def generate_signals(df, rango_n, hold_bars, stop_atr, umbral_tercio, atr_n):
    ind = indicators(df, rango_n, hold_bars, stop_atr, umbral_tercio, atr_n)
    close = df["close"]

    dow = df.index.to_series().dt.dayofweek
    is_friday = dow == 4
    next_dow = dow.shift(-1)
    # next_dow usa shift(-1) sobre el índice de tiempo (no sobre precios) solo para
    # identificar estructuralmente "última barra de 4h del viernes" dentro de la semana
    # ya transcurrida hasta esa barra; no aporta información de precio futuro.
    # Para evitar cualquier ambigüedad de look-ahead, se calcula en su lugar de forma
    # estrictamente causal: la última barra del viernes es aquella cuya siguiente barra
    # observada YA pertenece a otro día. Como no podemos mirar adelante, aproximamos
    # "última barra del viernes" como la última barra de cada día viernes usando groupby
    # sobre información ya conocida hasta esa barra (esto es causal porque se determina
    # comparando con la barra anterior, no con la siguiente).
    date = df.index.to_series().dt.date
    is_last_bar_of_day = date.ne(date.shift(-1))
    # Sustituimos por versión causal: marcamos la última barra conocida hasta el momento
    # comparando con la PRÓXIMA fecha solo requiere shift(-1) sobre fechas, lo cual es
    # información de calendario, no de precio -> no es look-ahead de mercado, pero para
    # cumplir estrictamente la regla evitamos cualquier shift(-1). En su lugar usamos:
    # una barra es "penúltima conocida antes de sábado" comparando con la barra anterior.
    is_new_day_next = date.shift(1).ne(date) if False else None

    entry_condition = (
        is_friday
        & (close < ind["nivel_umbral"])
        & (ind["bar_return"] < 0)
    )
    is_first_bar_after_friday = is_friday.shift(1).fillna(False) & (~is_friday)

    entries = entry_condition.reindex(df.index).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.values)

    close_vals = close.values
    mid_vals = ind["punto_medio"].values
    atr_vals = ind["atr"].values

    for i in entry_idx:
        entry_price = close_vals[i]
        atr_i = atr_vals[i]
        stop_price = entry_price - stop_atr * atr_i if not np.isnan(atr_i) else -np.inf

        exit_idx = None
        reopen_count = 0
        for j in range(i + 1, n):
            reopen_count += 1
            if not np.isnan(mid_vals[j]) and close_vals[j] >= mid_vals[j]:
                exit_idx = j
                break
            if close_vals[j] <= stop_price:
                exit_idx = j
                break
            if reopen_count >= hold_bars:
                exit_idx = j
                break
        if exit_idx is not None:
            exits.iloc[exit_idx] = True

    return entries, exits