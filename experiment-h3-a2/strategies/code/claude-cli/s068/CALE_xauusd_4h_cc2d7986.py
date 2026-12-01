import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_ret": (-0.02, 0.02, "float"),
    "hold_bars": (1, 12, "int"),
    "stop_atr": (0.5, 5.0, "float"),
    "atr_period": (5, 30, "int"),
}


def _build_causal_features(df, atr_period):
    """Construye todas las series intermedias usando solo información
    disponible hasta la barra actual (nunca datos futuros)."""

    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    date_only = pd.Series(df.index.normalize(), index=df.index)

    # Barra != día anterior -> primera barra del día. shift(1) mira hacia
    # atrás (pasado), nunca hacia adelante. La primera fila queda marcada
    # como "primera del día" porque NaT != cualquier fecha es True.
    prev_date = date_only.shift(1)
    is_first_bar_of_day = (date_only != prev_date)

    # Open del día: dentro de cada día, el primer valor de 'open' ya se
    # conoce desde la primera barra de ese mismo día (no requiere ver el
    # resto del día), por lo que transform('first') es causal.
    day_open = df.groupby(date_only)["open"].transform("first")

    # Retorno del día anterior evaluado en la primera barra del día
    # siguiente: usamos shift(1) sobre el cierre de la barra previa y sobre
    # el open del día previo. Ambos valores están completamente fijados
    # antes de que empiece el día actual: no hay lookahead.
    prev_bar_close = close.shift(1)
    prev_day_open = day_open.shift(1)
    prev_weekday = weekday.shift(1)

    prev_day_return = (prev_bar_close - prev_day_open) / prev_day_open

    # ATR clásico (True Range con cierre previo), causal por construcción:
    # en la barra i solo usa high_i, low_i, close_{i-1}.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Para el stop usamos el ATR conocido ANTES de que abra la barra
    # actual (shift(1)): evita usar el rango de la propia barra de salida
    # para definir su propio nivel de stop.
    atr_for_stop = atr.shift(1)

    return {
        "weekday": weekday,
        "is_first_bar_of_day": is_first_bar_of_day,
        "day_open": day_open,
        "prev_bar_close": prev_bar_close,
        "prev_day_open": prev_day_open,
        "prev_weekday": prev_weekday,
        "prev_day_return": prev_day_return,
        "atr": atr,
        "atr_for_stop": atr_for_stop,
    }


def indicators(df, umbral_ret, hold_bars, stop_atr, atr_period):
    feats = _build_causal_features(df, atr_period)

    entry_condition = (
        (feats["weekday"] == 2)
        & feats["is_first_bar_of_day"]
        & (feats["prev_weekday"] == 1)
        & (feats["prev_day_return"] < umbral_ret)
    )

    out = pd.DataFrame(index=df.index)
    out["weekday"] = feats["weekday"]
    out["is_first_bar_of_day"] = feats["is_first_bar_of_day"].astype(int)
    out["day_open"] = feats["day_open"]
    out["prev_day_open"] = feats["prev_day_open"]
    out["prev_bar_close"] = feats["prev_bar_close"]
    out["prev_day_return"] = feats["prev_day_return"]
    out["atr"] = feats["atr"]
    out["atr_for_stop"] = feats["atr_for_stop"]
    out["entry_condition"] = entry_condition.astype(int)
    return out


def generate_signals(df, umbral_ret, hold_bars, stop_atr, atr_period):
    feats = _build_causal_features(df, atr_period)

    entry_condition = (
        (feats["weekday"] == 2)
        & feats["is_first_bar_of_day"]
        & (feats["prev_weekday"] == 1)
        & (feats["prev_day_return"] < umbral_ret)
    ).fillna(False).to_numpy()

    open_arr = df["open"].to_numpy()
    low_arr = df["low"].to_numpy()
    atr_stop_arr = feats["atr_for_stop"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1

            atr_val = atr_stop_arr[i]
            if not np.isnan(atr_val):
                stop_level = entry_price - stop_atr * atr_val
                hit_stop = low_arr[i] <= stop_level
            else:
                hit_stop = False

            hit_time = bars_held >= hold_bars

            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_held = 0
        else:
            if entry_condition[i]:
                entries[i] = True
                in_position = True
                entry_price = open_arr[i]
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s