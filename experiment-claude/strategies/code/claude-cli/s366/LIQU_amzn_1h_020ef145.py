import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "gap_mult": (0.3, 2.5, "float"),
    "hold_bars": (3, 40, "int"),
    "recovery_frac": (0.3, 1.0, "float"),
}


def _session_dates(df):
    idx = df.index
    if hasattr(idx, "date"):
        dates = pd.Series(idx.date, index=idx)
    else:
        dates = pd.Series(pd.to_datetime(idx).date, index=idx)
    return dates


def indicators(df, atr_len, gap_mult, hold_bars, recovery_frac):
    atr_len = int(atr_len)
    hold_bars = int(hold_bars)

    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    # True range y ATR usando solo barras pasadas (shift(1) = ATR conocido
    # al inicio de la barra actual, antes de que esta se forme).
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean().shift(1)

    dates = _session_dates(df)
    prev_dates = dates.shift(1)
    is_new_day = (dates != prev_dates)
    is_new_day.iloc[0] = False  # no hay sesion previa con la que comparar

    gap = prev_close - open_  # positivo = gap bajista
    body = close - open_

    # Nivel de recuperacion objetivo, calculado solo con datos de la propia
    # barra de apertura de sesion (open actual y cierre previo: ambos
    # conocidos al cierre de esa barra). No usa nada posterior.
    target_close = open_ + recovery_frac * (prev_close - open_)

    out = pd.DataFrame(
        {
            "atr": atr,
            "gap": gap,
            "tr": tr,
            "body": body,
            "is_new_day": is_new_day.astype(float),
            "target_close": target_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_len, gap_mult, hold_bars, recovery_frac):
    atr_len = int(atr_len)
    hold_bars = int(hold_bars)

    ind = indicators(df, atr_len, gap_mult, hold_bars, recovery_frac)
    close = df["close"]
    open_ = df["open"]

    dates = _session_dates(df)
    is_new_day = ind["is_new_day"].astype(bool)
    atr = ind["atr"]
    gap = ind["gap"]
    body = ind["body"]
    target_close = ind["target_close"]

    # Señal detectada en la primera barra de la sesion (ya cerrada):
    # gap bajista mayor que gap_mult*ATR y barra de absorcion (cierre > apertura).
    first_bar_signal = (
        is_new_day
        & atr.notna()
        & gap.notna()
        & (gap > gap_mult * atr)
        & (body > 0)
    )

    # La entrada real ocurre en la apertura de la barra siguiente (segunda
    # barra de la sesion). Esto es puramente un desplazamiento hacia
    # adelante de una señal ya conocida: no usa informacion futura.
    entry_candidate = first_bar_signal.shift(1).fillna(False)

    n = len(df)
    dates_arr = dates.values
    is_new_day_arr = is_new_day.values
    close_arr = close.values
    target_arr = target_close.values
    entry_candidate_arr = entry_candidate.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    entry_day = None
    current_target = np.nan

    for i in range(n):
        exited_this_bar = False
        if in_position:
            cond_newday = bool(is_new_day_arr[i]) and (dates_arr[i] != entry_day)
            cond_target = (not np.isnan(current_target)) and (close_arr[i] >= current_target)
            cond_time = (i - entry_i) >= hold_bars
            if cond_newday or cond_target or cond_time:
                exits[i] = True
                in_position = False
                exited_this_bar = True

        if (not in_position) and (not exited_this_bar) and bool(entry_candidate_arr[i]):
            entries[i] = True
            in_position = True
            entry_i = i
            entry_day = dates_arr[i]
            # El objetivo fue calculado en la barra anterior (la primera
            # barra de la sesion), dato ya disponible al entrar en esta barra.
            current_target = target_arr[i - 1] if i - 1 >= 0 else np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits