import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre_viernes": (10, 23, "int"),
    "n_barras_debilidad": (1, 6, "int"),
    "umbral_debilidad": (0.1, 2.0, "float"),
    "hold_bars": (1, 10, "int"),
    "take_atr": (0.5, 4.0, "float"),
}


def indicators(df, hora_cierre_viernes, n_barras_debilidad, umbral_debilidad, hold_bars, take_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret1 = close.pct_change()
    ret_cum = close.pct_change(n_barras_debilidad)
    std60 = ret1.rolling(60, min_periods=20).std()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    # El par solo puede cerrar en las horas de la rejilla de barras de 4h.
    # Se busca la hora de la rejilla mas cercana al parametro solicitado,
    # evitando que el parametro apunte a una hora que nunca existe en el indice.
    grid_hours = [0, 4, 8, 12, 16, 20]
    target_hour = min(grid_hours, key=lambda h: abs(h - hora_cierre_viernes))

    is_friday_close = pd.Series(
        (df.index.weekday == 4) & (df.index.hour == target_hour),
        index=df.index,
    ).astype(float)

    weakness_threshold = -umbral_debilidad * std60

    out = pd.DataFrame(
        {
            "ret_cum": ret_cum,
            "std60": std60,
            "atr14": atr14,
            "is_friday_close": is_friday_close,
            "weakness_threshold": weakness_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre_viernes, n_barras_debilidad, umbral_debilidad, hold_bars, take_atr):
    ind = indicators(
        df,
        hora_cierre_viernes,
        n_barras_debilidad,
        umbral_debilidad,
        hold_bars,
        take_atr,
    )
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_entry = (
        (ind["is_friday_close"] > 0.5)
        & ind["ret_cum"].notna()
        & ind["std60"].notna()
        & (ind["ret_cum"] < ind["weakness_threshold"])
    )

    cond_arr = cond_entry.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = ind["atr14"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if cond_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_arr[i]
        else:
            bars_held = i - entry_idx
            atr_val = atr_arr[entry_idx]
            take_profit_hit = False
            if not np.isnan(atr_val) and atr_val > 0:
                move = close_arr[i] - entry_price
                take_profit_hit = move > take_atr * atr_val

            if bars_held >= hold_bars or take_profit_hit:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    # Forzar cierre de una posicion que quede abierta al final de la serie.
    if in_position:
        exits_arr[n - 1] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits