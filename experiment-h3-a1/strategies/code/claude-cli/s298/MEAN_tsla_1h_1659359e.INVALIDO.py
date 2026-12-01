import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N_atr": (5, 30, "int"),
    "k_gap": (0.3, 2.5, "float"),
    "min_reject_frac": (0.0, 0.8, "float"),
    "hold_bars": (2, 20, "int"),
}


def _daily_context(df, N_atr):
    """Construye, sin usar información futura, las series diarias necesarias
    para el hueco de apertura y el ATR diario, e indica la primera y la
    última barra de cada día de sesión."""
    day_key = pd.Series(df.index.normalize(), index=df.index)

    daily_o = df["open"].groupby(day_key).first()
    daily_h = df["high"].groupby(day_key).max()
    daily_l = df["low"].groupby(day_key).min()
    daily_c = df["close"].groupby(day_key).last()

    prev_close = daily_c.shift(1)

    tr = pd.concat(
        [
            daily_h - daily_l,
            (daily_h - prev_close).abs(),
            (daily_l - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR del día D usa solo días ya cerrados: TR de D-N_atr .. D-1
    atr_d = tr.rolling(N_atr, min_periods=N_atr).mean().shift(1)

    gap = (daily_o - prev_close) / atr_d

    # Mapear series diarias (indexadas por día) a cada barra intradía
    atr_d_bar = day_key.map(atr_d)
    gap_bar = day_key.map(gap)
    day_open_bar = day_key.map(daily_o)

    ts = df.index.to_series()
    first_ts_of_day = ts.groupby(day_key).transform("min")
    last_ts_of_day = ts.groupby(day_key).transform("max")
    is_first_bar = (ts.values == first_ts_of_day.values)
    is_last_bar = (ts.values == last_ts_of_day.values)

    return atr_d_bar, gap_bar, day_open_bar, is_first_bar, is_last_bar


def indicators(df, N_atr, k_gap, min_reject_frac, hold_bars):
    atr_d_bar, gap_bar, day_open_bar, is_first_bar, is_last_bar = _daily_context(
        df, N_atr
    )

    rng = (df["high"] - df["low"]).replace(0.0, np.nan)
    reject_frac = (df["close"] - df["low"]) / rng
    reject_frac = reject_frac.fillna(0.0)

    out = pd.DataFrame(index=df.index)
    out["atr_d"] = atr_d_bar.values
    out["gap"] = gap_bar.values
    out["day_open"] = day_open_bar.values
    out["reject_frac"] = reject_frac.values
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    out["gap_threshold"] = -k_gap
    out["reject_threshold"] = min_reject_frac
    return out


def generate_signals(df, N_atr, k_gap, min_reject_frac, hold_bars):
    ind = indicators(df, N_atr, k_gap, min_reject_frac, hold_bars)

    gap = ind["gap"].values
    day_open = ind["day_open"].values
    reject_frac = ind["reject_frac"].values
    is_first_bar = ind["is_first_bar"].values.astype(bool)
    is_last_bar = ind["is_last_bar"].values.astype(bool)
    close = df["close"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    bars_since_entry = 0
    entry_day_open = np.nan

    for i in range(n):
        if in_pos:
            bars_since_entry += 1
            exit_now = False

            if close[i] > entry_day_open:
                exit_now = True
            elif bars_since_entry >= hold_bars:
                exit_now = True
            elif is_last_bar[i]:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_pos = False
                entry_day_open = np.nan

        if (not in_pos) and is_first_bar[i]:
            g = gap[i]
            rf = reject_frac[i]
            if np.isfinite(g) and (g <= -k_gap) and (rf >= min_reject_frac):
                entries[i] = True
                in_pos = True
                bars_since_entry = 0
                entry_day_open = day_open[i]
                # si la sesión tiene una sola barra, se fuerza el cierre ya
                if is_last_bar[i]:
                    exits[i] = True
                    in_pos = False
                    entry_day_open = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits