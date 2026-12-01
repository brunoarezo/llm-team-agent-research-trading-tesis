import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (10, 20, "int"),
    "ratio_rango": (0.5, 2.5, "float"),
    "n_atr": (5, 40, "int"),
    "hold_bars": (1, 6, "int"),
}


def _session_ids(df):
    # Identifica la sesion (dia de calendario) de cada barra horaria.
    return pd.Series(df.index.date, index=df.index)


def indicators(df, hora_entrada, ratio_rango, n_atr, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    session_id = _session_ids(df)

    # --- Rango acumulado de la sesion en curso, usando solo barras ya cerradas ---
    cum_high = high.groupby(session_id).cummax()
    cum_low = low.groupby(session_id).cummin()
    range_acum = cum_high - cum_low
    mid_acum = (cum_high + cum_low) / 2.0

    # --- ATR de referencia calculado con sesiones PREVIAS completas (sin lookahead) ---
    daily_high = df.groupby(session_id)["high"].max()
    daily_low = df.groupby(session_id)["low"].min()
    daily_close = df.groupby(session_id)["close"].last()
    prev_close = daily_close.shift(1)

    tr1 = daily_high - daily_low
    tr2 = (daily_high - prev_close).abs()
    tr3 = (daily_low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr_daily = true_range.rolling(n_atr, min_periods=n_atr).mean()
    # Shift(1): el ATR usado en la sesion d solo conoce sesiones hasta d-1.
    atr_ref_daily = atr_daily.shift(1)

    atr_ref = session_id.map(atr_ref_daily)

    rango_rel = range_acum / atr_ref

    out = pd.DataFrame(
        {
            "cum_high": cum_high,
            "cum_low": cum_low,
            "range_acum": range_acum,
            "mid_acum": mid_acum,
            "atr_ref": atr_ref,
            "rango_rel": rango_rel,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, ratio_rango, n_atr, hold_bars):
    ind = indicators(df, hora_entrada, ratio_rango, n_atr, hold_bars)
    close = df["close"]

    session_id = _session_ids(df)

    tercio_inferior = close <= (ind["cum_low"] + ind["range_acum"] / 3.0)
    rango_suficiente = ind["rango_rel"] >= ratio_rango
    presion_venta = close < close.shift(1)
    hora_ok = pd.Series(df.index.hour == hora_entrada, index=df.index)
    validos = ind["range_acum"].notna() & ind["atr_ref"].notna() & (ind["range_acum"] > 0)

    entry_candidate = (
        hora_ok
        & tercio_inferior
        & rango_suficiente
        & presion_venta
        & validos
    ).fillna(False).to_numpy()

    mid_acum = ind["mid_acum"].to_numpy()
    close_arr = close.to_numpy()
    n = len(df)

    # Indice (posicion) del ultimo bar de cada sesion, calculado una sola vez
    codes, _ = pd.factorize(session_id.to_numpy())
    session_end_idx = np.empty(n, dtype=int)
    last_idx = n - 1
    for i in range(n - 1, -1, -1):
        if i == n - 1 or codes[i + 1] != codes[i]:
            last_idx = i
        session_end_idx[i] = last_idx

    entries_final = np.zeros(n, dtype=bool)
    exits_final = np.zeros(n, dtype=bool)

    in_position = False
    exit_bar = -1
    mid_target = np.nan

    for i in range(n):
        if in_position:
            hit_target = close_arr[i] > mid_target
            hit_timeout = i >= exit_bar
            if hit_target or hit_timeout:
                exits_final[i] = True
                in_position = False
            continue

        if entry_candidate[i]:
            entries_final[i] = True
            in_position = True
            mid_target = mid_acum[i]
            exit_bar = min(i + hold_bars, session_end_idx[i])

    entries = pd.Series(entries_final, index=df.index)
    exits = pd.Series(exits_final, index=df.index)

    return entries, exits