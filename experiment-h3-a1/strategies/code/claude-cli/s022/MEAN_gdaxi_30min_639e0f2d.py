import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "umbral_gap": (0.5, 3.0, "float"),
    "hold_max": (2, 20, "int"),
    "confirm_frac": (0.0, 0.6, "float"),
}


def _session_start_mask(df):
    # Detecta la primera barra de cada sesión europea a partir de un salto
    # en el índice temporal respecto al espaciado habitual entre barras.
    # Es causal: cada valor solo compara la barra actual con la anterior.
    deltas = df.index.to_series().diff()
    mode_vals = deltas.mode(dropna=True)
    typical = mode_vals.iloc[0] if len(mode_vals) else pd.Timedelta(minutes=30)
    is_start = deltas > (typical * 1.5)
    return is_start.fillna(False)


def indicators(df, n_atr, umbral_gap, hold_max, confirm_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    atr_pct = atr / prev_close
    atr_pct = atr_pct.where(atr_pct > 0)

    is_session_start = _session_start_mask(df)

    gap = np.log(open_) - np.log(prev_close)
    gap_norm = gap / atr_pct

    bar_range = (high - low).where((high - low) > 0)
    confirm_ratio = (close - low) / bar_range
    confirm_ok = confirm_ratio > confirm_frac

    gap_signal_raw = is_session_start & (gap_norm < -umbral_gap)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pct": atr_pct,
            "prev_session_close": prev_close,
            "gap": gap,
            "gap_norm": gap_norm,
            "is_session_start": is_session_start,
            "confirm_ratio": confirm_ratio,
            "confirm_ok": confirm_ok,
            "gap_signal_raw": gap_signal_raw,
            "hold_max": hold_max,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, umbral_gap, hold_max, confirm_frac):
    ind = indicators(df, n_atr, umbral_gap, hold_max, confirm_frac)

    raw_entry = (ind["gap_signal_raw"] & ind["confirm_ok"]).fillna(False).to_numpy()
    target_level = ind["prev_session_close"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    exit_target = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                exit_target = target_level[i]
                bars_held = 0
        else:
            bars_held += 1
            gap_closed = (not np.isnan(exit_target)) and (close[i] > exit_target)
            time_out = bars_held >= hold_max
            if gap_closed or time_out:
                exits[i] = True
                in_position = False
                exit_target = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits