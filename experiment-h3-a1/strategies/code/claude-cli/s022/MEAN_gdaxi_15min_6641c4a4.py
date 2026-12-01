import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_dias": (10, 60, "int"),
    "range_mult": (1.2, 3.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "hold_bars": (2, 12, "int"),
    "low_frac": (0.15, 0.5, "float"),
}


def _open_bar_mask(df):
    # Marca la primera barra de cada sesion (dia calendario) sin usar
    # informacion futura: solo compara la fecha de la barra actual con la
    # de la barra anterior.
    day_id = pd.Series(df.index.date, index=df.index)
    prev_day_id = day_id.shift(1)
    is_open = (day_id != prev_day_id)
    is_open.iloc[0] = True
    return is_open


def indicators(df, n_dias, range_mult, vol_mult, hold_bars, low_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    is_open_bar = _open_bar_mask(df)

    bar_range = high - low
    bar_range_safe = bar_range.replace(0.0, np.nan)

    # Serie compacta con el rango y el volumen SOLO de las barras de apertura,
    # en orden temporal de sesion.
    open_range_series = bar_range[is_open_bar]
    open_volume_series = volume[is_open_bar]

    min_p = max(3, n_dias // 2)

    # Mediana movil de las ultimas n_dias sesiones, desplazada una sesion
    # para que la baseline de la sesion t solo use sesiones anteriores a t.
    range_baseline_sessions = (
        open_range_series.rolling(n_dias, min_periods=min_p).median().shift(1)
    )
    volume_baseline_sessions = (
        open_volume_series.rolling(n_dias, min_periods=min_p).median().shift(1)
    )

    range_baseline = pd.Series(np.nan, index=df.index)
    range_baseline.loc[range_baseline_sessions.index] = range_baseline_sessions.values
    range_baseline = range_baseline.ffill()

    volume_baseline = pd.Series(np.nan, index=df.index)
    volume_baseline.loc[volume_baseline_sessions.index] = volume_baseline_sessions.values
    volume_baseline = volume_baseline.ffill()

    close_pos_in_range = (close - low) / bar_range_safe
    mid_price = (high + low) / 2.0

    out = pd.DataFrame(index=df.index)
    out["is_open_bar"] = is_open_bar.astype(float)
    out["bar_range"] = bar_range
    out["range_baseline"] = range_baseline
    out["bar_volume"] = volume
    out["volume_baseline"] = volume_baseline
    out["close_pos_in_range"] = close_pos_in_range
    out["mid_price"] = mid_price
    out["low_frac_level"] = low + low_frac * bar_range
    return out


def generate_signals(df, n_dias, range_mult, vol_mult, hold_bars, low_frac):
    ind = indicators(df, n_dias, range_mult, vol_mult, hold_bars, low_frac)

    is_open_bar = _open_bar_mask(df)

    cond_close_low = df["close"] <= ind["low_frac_level"]
    cond_range = ind["bar_range"] > (range_mult * ind["range_baseline"])
    cond_vol = ind["bar_volume"] > (vol_mult * ind["volume_baseline"])

    signal = is_open_bar & cond_close_low & cond_range & cond_vol
    signal = signal.fillna(False)

    n = len(df)
    close_vals = df["close"].to_numpy()
    mid_vals = ind["mid_price"].to_numpy()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    signal_positions = np.flatnonzero(signal.to_numpy())

    for pos in signal_positions:
        entries.iloc[pos] = True
        mid_val = mid_vals[pos]
        end_search = min(pos + hold_bars, n - 1)

        exit_pos = end_search
        for j in range(pos + 1, end_search + 1):
            if close_vals[j] > mid_val:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits