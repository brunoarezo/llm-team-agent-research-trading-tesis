import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (6, 12, "int"),
    "umbral_gap": (0.001, 0.02, "float"),
    "ratio_vol": (0.2, 1.0, "float"),
    "n_ref": (5, 60, "int"),
    "hold_bars": (2, 30, "int"),
}


def _session_calcs(df, hora_apertura, n_ref):
    """Calculos comunes: hueco de apertura de sesion y volumen relativo
    de la primera barra frente a su mediana historica. Todo causal."""
    is_open_bar = pd.Series(df.index.hour == hora_apertura, index=df.index)

    prev_close = df["close"].shift(1)
    gap = df["open"] / prev_close - 1.0
    gap = gap.where(is_open_bar)  # solo tiene sentido en la primera barra de sesion

    # Volumen de la primera barra de cada sesion, en orden cronologico
    session_vol = df.loc[is_open_bar, "volume"]

    # Mediana de las n_ref sesiones ANTERIORES (excluye la barra actual: shift(1))
    min_p = max(3, n_ref // 3)
    vol_median_ref_subset = session_vol.shift(1).rolling(
        window=n_ref, min_periods=min_p
    ).median()

    # Reindexar a la longitud completa del df; los valores caen exactamente
    # en las filas de apertura de sesion (no hay fuga de futuro: ffill solo
    # propaga valores ya conocidos hacia adelante en el tiempo).
    vol_median_ref = vol_median_ref_subset.reindex(df.index).ffill()

    vol_ratio = df["volume"] / vol_median_ref

    return is_open_bar, prev_close, gap, vol_median_ref, vol_ratio


def indicators(df, hora_apertura, umbral_gap, ratio_vol, n_ref, hold_bars):
    is_open_bar, prev_close, gap, vol_median_ref, vol_ratio = _session_calcs(
        df, hora_apertura, n_ref
    )

    out = pd.DataFrame(index=df.index)
    out["is_open_bar"] = is_open_bar.astype(float)
    out["prev_session_close"] = prev_close
    out["gap"] = gap
    out["vol_median_ref"] = vol_median_ref
    out["vol_ratio"] = vol_ratio
    out["umbral_gap"] = umbral_gap
    out["ratio_vol"] = ratio_vol
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, hora_apertura, umbral_gap, ratio_vol, n_ref, hold_bars):
    is_open_bar, prev_close, gap, vol_median_ref, vol_ratio = _session_calcs(
        df, hora_apertura, n_ref
    )

    condicion_gap = gap < -umbral_gap
    condicion_vol = vol_ratio < ratio_vol
    signal = (is_open_bar & condicion_gap & condicion_vol).fillna(False)

    n = len(df)
    close_vals = df["close"].values
    prev_close_vals = prev_close.values
    signal_vals = signal.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    entry_bar = -1
    ref_close = np.nan

    for i in range(n):
        if not in_pos:
            if signal_vals[i]:
                entries_arr[i] = True
                in_pos = True
                entry_bar = i
                # cierre de la ultima barra de la sesion anterior al hueco
                ref_close = prev_close_vals[i]
        else:
            bars_since_entry = i - entry_bar
            recovered = (not np.isnan(ref_close)) and (close_vals[i] >= ref_close)
            if recovered or bars_since_entry >= hold_bars:
                exits_arr[i] = True
                in_pos = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits