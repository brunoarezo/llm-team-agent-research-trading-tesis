import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 35, "int"),
    "exp_mult": (0.8, 1.6, "float"),
    "stop_atr": (0.8, 2.5, "float"),
    "hold_max": (2, 7, "int"),
}


def _session_groups(df):
    # Agrupa por día de sesión (fecha calendario del índice)
    return df.index.normalize()


def _daily_range_stats(df, n_vol):
    day = _session_groups(df)
    day_high = df["high"].groupby(day).cummax()
    day_low = df["low"].groupby(day).cummin()
    intraday_range = day_high - day_low

    # rango final de cada día (para construir el histórico de rangos)
    daily_final_range = intraday_range.groupby(day).transform("last")
    # serie de rango diario único por día, indexada por día
    one_per_day = daily_final_range.groupby(day).last()
    # media móvil de los últimos n_vol días completos (excluye el día actual)
    avg_range_per_day = one_per_day.rolling(n_vol, min_periods=n_vol).mean().shift(1)
    # mapear ese promedio (del día anterior disponible) a cada barra de su día correspondiente
    avg_range_mapped = day.to_series().map(avg_range_per_day)
    avg_range_mapped.index = df.index

    return intraday_range, avg_range_mapped, day


def indicators(df, n_vol, exp_mult, stop_atr, hold_max):
    intraday_range, avg_range_mapped, day = _daily_range_stats(df, n_vol)

    day_open = df["open"].groupby(day).transform("first")
    day_return = df["close"] - day_open

    range_ratio = intraday_range / avg_range_mapped

    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    is_last_bar_of_day = day.to_series().values != np.roll(day.to_series().values, -1)
    is_last_bar_of_day = pd.Series(is_last_bar_of_day, index=df.index)
    is_last_bar_of_day.iloc[-1] = True

    out = pd.DataFrame({
        "intraday_range": intraday_range,
        "avg_range_ref": avg_range_mapped,
        "range_ratio": range_ratio,
        "day_return": day_return,
        "atr14": atr14,
        "is_last_bar_of_day": is_last_bar_of_day.astype(float),
    }, index=df.index)

    return out


def generate_signals(df, n_vol, exp_mult, stop_atr, hold_max):
    ind = indicators(df, n_vol, exp_mult, stop_atr, hold_max)

    expanded = ind["range_ratio"] > exp_mult
    neg_day = ind["day_return"] < 0
    last_bar = ind["is_last_bar_of_day"] > 0.5

    condition = expanded & neg_day & last_bar

    # Entrada en la apertura de la barra siguiente al cierre de la última barra de sesión
    entries = condition.shift(1, fill_value=False)
    # No se puede entrar en la última barra absoluta del dataset (no hay barra siguiente)
    if len(entries) > 0:
        entries.iloc[-1] = False

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    close_vals = df["close"].values
    atr_vals = ind["atr14"].values
    open_vals = df["open"].values

    day_arr = _session_groups(df)
    day_codes = pd.factorize(day_arr)[0]

    for idx in entry_idx:
        entry_price = open_vals[idx]
        entry_day_code = day_codes[idx]

        # buscar el inicio de la siguiente sesión (primer día distinto al de entrada)
        next_session_start = None
        for j in range(idx + 1, n):
            if day_codes[j] != entry_day_code:
                next_session_start = j
                break

        if next_session_start is None:
            # no hay sesión siguiente disponible en los datos; usar hold_max como límite
            exit_idx = min(idx + hold_max, n - 1)
            exits.iloc[exit_idx] = True
            continue

        # salida objetivo: apertura de la segunda barra de la sesión siguiente
        target_exit = next_session_start + 1
        max_hold_exit = idx + hold_max
        planned_exit = min(target_exit, max_hold_exit, n - 1)

        atr_at_entry = atr_vals[idx]
        stop_level = entry_price - stop_atr * atr_at_entry if not np.isnan(atr_at_entry) else -np.inf

        exit_bar = planned_exit
        for k in range(idx + 1, min(planned_exit, n - 1) + 1):
            if close_vals[k] < stop_level:
                exit_bar = k
                break

        exit_bar = min(exit_bar, n - 1)
        exits.iloc[exit_bar] = True

    return entries, exits