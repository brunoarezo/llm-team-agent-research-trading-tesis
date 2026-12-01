import numpy as np
import pandas as pd

PARAM_SPACE = {
    "step_atr": (0.0, 1.0, "float"),
    "buf_atr": (0.0, 0.6, "float"),
    "k": (5, 30, "int"),
    "hold_bars": (8, 40, "int"),
}


def _daily_reference_series(df):
    """
    Para cada barra devuelve close_d(D1), close_d(D2) y low_d(D1), donde D1/D2
    son el ultimo dia de broker completo antes de t y el anterior a ese.
    Se calcula sobre TODAS las barras (incluida hour==0).
    """
    day = df.index.normalize()

    daily_close = df["close"].groupby(day).last()
    daily_low = df["low"].groupby(day).min()
    unique_days = daily_close.index  # ya viene ordenado por groupby

    pos_map = pd.Series(np.arange(len(unique_days)), index=unique_days)
    row_pos = day.map(pos_map).to_numpy(dtype=float)

    close_vals = daily_close.to_numpy(dtype=float)
    low_vals = daily_low.to_numpy(dtype=float)

    def _lagged(vals, lag):
        pos = row_pos - lag
        valid = pos >= 0
        safe_pos = np.where(valid, pos, 0).astype(int)
        out = np.where(valid, vals[safe_pos], np.nan)
        return out

    close_d_D1 = _lagged(close_vals, 1)
    close_d_D2 = _lagged(close_vals, 2)
    low_d_D1 = _lagged(low_vals, 1)

    idx = df.index
    return (
        pd.Series(close_d_D1, index=idx),
        pd.Series(close_d_D2, index=idx),
        pd.Series(low_d_D1, index=idx),
    )


def _atr24(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    # Promedio de 24 barras hasta t-1 (shift(1) evita usar la barra actual).
    atr = tr.rolling(24).mean().shift(1)
    return atr


def indicators(df, step_atr, buf_atr, k, hold_bars):
    close_d_D1, close_d_D2, low_d_D1 = _daily_reference_series(df)
    atr24 = _atr24(df)
    hour = pd.Series(df.index.hour, index=df.index)
    close_shift_k = df["close"].shift(k)

    daily_step_threshold = close_d_D2 + step_atr * atr24
    construction_threshold = close_d_D1 + buf_atr * atr24

    out = pd.DataFrame(
        {
            "atr24": atr24,
            "close_d_D1": close_d_D1,
            "close_d_D2": close_d_D2,
            "low_d_D1": low_d_D1,
            "close_shift_k": close_shift_k,
            "hour": hour,
            "daily_step_threshold": daily_step_threshold,
            "construction_threshold": construction_threshold,
        },
        index=df.index,
    )
    # hold_bars no altera indicadores continuos de entrada, solo la salida
    # (se usa en generate_signals); se declara aqui por contrato de firma.
    _ = hold_bars
    return out


def generate_signals(df, step_atr, buf_atr, k, hold_bars):
    ind = indicators(df, step_atr, buf_atr, k, hold_bars)

    close = df["close"].to_numpy(dtype=float)
    hour = ind["hour"].to_numpy(dtype=int)
    close_d_D1 = ind["close_d_D1"].to_numpy(dtype=float)
    close_d_D2 = ind["close_d_D2"].to_numpy(dtype=float)
    low_d_D1 = ind["low_d_D1"].to_numpy(dtype=float)
    atr24 = ind["atr24"].to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_exit = False
    hold_count = 0
    low_d_D1_entry = np.nan
    entry_idx = -1

    valid_hours = (12, 16, 20)

    for i in range(n):
        h = hour[i]

        if not in_position:
            if h in valid_hours and i >= k:
                c_d1 = close_d_D1[i]
                c_d2 = close_d_D2[i]
                a = atr24[i]
                if not (np.isnan(c_d1) or np.isnan(c_d2) or np.isnan(a)):
                    cond_step = c_d1 > c_d2 + step_atr * a
                    cond_build = close[i] > c_d1 + buf_atr * a
                    cond_mom = close[i] > close[i - k]
                    if cond_step and cond_build and cond_mom:
                        entries[i] = True
                        in_position = True
                        pending_exit = False
                        hold_count = 0
                        low_d_D1_entry = low_d_D1[i]
                        entry_idx = i
            continue

        # en posicion
        if h == 0:
            # la barra hour==0 no abre, no cierra ni cuenta en hold_bars;
            # solo puede "armar" una salida pendiente a ejecutar despues.
            if (not np.isnan(low_d_D1_entry)) and close[i] < low_d_D1_entry:
                pending_exit = True
            continue

        if i > entry_idx:
            hold_count += 1

        cond_a = hold_count >= hold_bars
        cond_b = (not np.isnan(low_d_D1_entry)) and close[i] < low_d_D1_entry

        if pending_exit or cond_a or cond_b:
            exits[i] = True
            in_position = False
            pending_exit = False
            hold_count = 0
            low_d_D1_entry = np.nan
            entry_idx = -1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s