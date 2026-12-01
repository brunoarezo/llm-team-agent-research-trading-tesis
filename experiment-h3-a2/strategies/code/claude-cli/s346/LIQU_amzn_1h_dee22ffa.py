import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),          # dias para el ATR diario (normaliza el hueco)
    "k": (0.3, 3.0, "float"),           # multiplicador del ATR normalizado para el umbral de hueco
    "recover_frac": (0.2, 1.0, "float"),# fraccion del hueco que debe recuperarse para salir
    "hold_max": (2, 7, "int"),          # barras maximas (1h) dentro de la misma sesion
}


def _session_date(df):
    return pd.Series(df.index.date, index=df.index)


def _daily_causal_atr_norm(df, atr_len):
    """
    Calcula, para cada sesion D, el ATR(atr_len) normalizado conocido ANTES
    de que abra D: usa solo barras diarias agregadas hasta D-1 inclusive.
    Devuelve una Serie indexada por fecha (un valor por sesion).
    """
    date = _session_date(df)
    daily_open = df["open"].groupby(date).first()
    daily_high = df["high"].groupby(date).max()
    daily_low = df["low"].groupby(date).min()
    daily_close = df["close"].groupby(date).last()

    prev_close_daily = daily_close.shift(1)  # cierre de D-1, conocido antes de D
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close_daily).abs(),
            (daily_low - prev_close_daily).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_len, min_periods=atr_len).mean()

    # Para la sesion D solo puede usarse ATR calculado con datos hasta D-1:
    # atr_daily ya incorpora el rango de la propia sesion D (leakage), por
    # eso se desplaza una posicion mas antes de dividir por prev_close_daily.
    atr_daily_known_before_D = atr_daily.shift(1)
    atr_norm_daily = atr_daily_known_before_D / prev_close_daily
    return atr_norm_daily, prev_close_daily, daily_open


def indicators(df, atr_len, k, recover_frac, hold_max):
    date = _session_date(df)
    first_bar_mask = date.ne(date.shift(1))
    first_bar_mask.iloc[0] = True

    atr_norm_daily, prev_close_daily, _ = _daily_causal_atr_norm(df, atr_len)

    atr_norm_map = date.map(atr_norm_daily)
    prev_close_map = date.map(prev_close_daily)

    gap = pd.Series(np.nan, index=df.index)
    gap_thr = pd.Series(np.nan, index=df.index)
    rejection = pd.Series(np.nan, index=df.index)

    first_idx = df.index[first_bar_mask]
    gap.loc[first_idx] = df["open"].loc[first_idx] / prev_close_map.loc[first_idx] - 1.0
    gap_thr.loc[first_idx] = -k * atr_norm_map.loc[first_idx]

    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    rej_frac = (df["close"] - df["low"]) / bar_range
    rejection.loc[first_idx] = rej_frac.loc[first_idx]

    out = pd.DataFrame(
        {
            "gap": gap,
            "atr_norm": atr_norm_map,
            "gap_threshold": gap_thr,
            "rejection_frac": rejection,
            "first_bar": first_bar_mask.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_len, k, recover_frac, hold_max):
    n = len(df)
    date = _session_date(df)
    first_bar_mask = date.ne(date.shift(1))
    first_bar_mask.iloc[0] = True

    # ultima barra de cada sesion
    bar_num = date.groupby(date).cumcount() if False else None  # placeholder (no usado)
    session_group = date.groupby(date)
    session_size = date.map(session_group.size())
    bar_cumcount = pd.Series(
        df.groupby(date).cumcount().values, index=df.index
    )
    last_bar_mask = (bar_cumcount == (session_size - 1))

    atr_norm_daily, prev_close_daily, _ = _daily_causal_atr_norm(df, atr_len)
    atr_norm_map = date.map(atr_norm_daily)
    prev_close_map = date.map(prev_close_daily)

    open_ = df["open"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    gap_arr = (open_ / prev_close_map.to_numpy() - 1.0)
    atrnorm_arr = atr_norm_map.to_numpy()
    bar_range = np.where((high - low) == 0, np.nan, high - low)
    rejection_arr = (close - low) / bar_range
    prevclose_arr = prev_close_map.to_numpy()

    first_bar_arr = first_bar_mask.to_numpy()
    last_bar_arr = last_bar_mask.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    target = np.nan
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            cond_recover = close[i] >= target
            cond_time = bars_held >= hold_max
            cond_last = last_bar_arr[i]
            if cond_recover or cond_time or cond_last:
                exits[i] = True
                in_pos = False

        if (not in_pos) and first_bar_arr[i]:
            g = gap_arr[i]
            an = atrnorm_arr[i]
            rej = rejection_arr[i]
            if (
                np.isfinite(g)
                and np.isfinite(an)
                and an > 0
                and np.isfinite(rej)
                and g <= -k * an
                and rej > 0.5
            ):
                entries[i] = True
                in_pos = True
                bars_held = 0
                low0 = low[i]
                pc = prevclose_arr[i]
                target = low0 + recover_frac * (pc - low0)

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s