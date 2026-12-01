import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (6, 40, "int"),
    "vol_pct": (85.0, 99.5, "float"),
    "lookback": (300, 2500, "int"),
    "decay_ratio": (0.4, 0.85, "float"),
    "hold_bars": (5, 50, "int"),
}


def _realized_vol(df, vol_window):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    return log_ret.rolling(vol_window, min_periods=vol_window).std()


def indicators(df, vol_window, vol_pct, lookback, decay_ratio, hold_bars):
    rvol = _realized_vol(df, vol_window)

    # Percentil rolling de la volatilidad realizada dentro de la ventana lookback,
    # usando solo información pasada (incluida la barra actual).
    min_p = max(vol_window * 2, 20)
    pct_rank = rvol.rolling(lookback, min_periods=min_p).apply(
        lambda x: (x.rank(pct=True).iloc[-1]) * 100.0, raw=False
    )

    # Mínimo de los últimos vol_window cierres (solo pasado, incluye barra actual)
    rolling_min_close = df["close"].rolling(vol_window, min_periods=vol_window).min()

    out = pd.DataFrame(index=df.index)
    out["rvol"] = rvol
    out["pct_rank"] = pct_rank
    out["rolling_min_close"] = rolling_min_close
    out["vol_pct_threshold"] = vol_pct
    out["decay_ratio"] = decay_ratio
    return out


def generate_signals(df, vol_window, vol_pct, lookback, decay_ratio, hold_bars):
    ind = indicators(df, vol_window, vol_pct, lookback, decay_ratio, hold_bars)
    rvol = ind["rvol"]
    pct_rank = ind["pct_rank"]
    rolling_min_close = ind["rolling_min_close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    was_extreme = pct_rank >= vol_pct

    in_position = False
    entry_idx = -1
    peak_vol = np.nan
    # Rastreamos el pico de volatilidad más reciente observado "recientemente"
    # (desde el último episodio extremo no cerrado) para comparar el decaimiento.
    recent_peak = np.nan
    bars_since_extreme = None

    rvol_arr = rvol.to_numpy()
    was_extreme_arr = was_extreme.to_numpy()
    close_arr = df["close"].to_numpy()
    rmin_arr = rolling_min_close.to_numpy()

    for i in range(n):
        v = rvol_arr[i]

        if np.isnan(v):
            if in_position and (i - entry_idx) >= hold_bars:
                exits.iloc[i] = True
                in_position = False
            continue

        # Actualizar pico reciente: si esta barra es extrema, actualizamos/registramos pico
        if was_extreme_arr[i]:
            if np.isnan(recent_peak) or v > recent_peak:
                recent_peak = v
            bars_since_extreme = 0
        elif bars_since_extreme is not None:
            bars_since_extreme += 1
            # Si el episodio se "olvida" tras demasiadas barras sin nuevo pico, lo descartamos
            if bars_since_extreme > lookback:
                recent_peak = np.nan
                bars_since_extreme = None

        if in_position:
            # Salida por tiempo
            if (i - entry_idx) >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                continue
            # Salida por reaparición del pico original (episodio no terminó)
            if not np.isnan(peak_vol) and v >= peak_vol:
                exits.iloc[i] = True
                in_position = False
                continue
            continue

        # Buscar entrada: hubo un pico reciente, ahora la vol decayó por debajo de decay_ratio*pico,
        # y el cierre actual confirma que el desplome se detuvo (por encima del mínimo reciente).
        if (
            not np.isnan(recent_peak)
            and recent_peak > 0
            and v <= decay_ratio * recent_peak
            and not was_extreme_arr[i]
            and not np.isnan(rmin_arr[i])
            and close_arr[i] > rmin_arr[i]
        ):
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            peak_vol = recent_peak
            recent_peak = np.nan
            bars_since_extreme = None

    entries = entries & ~exits
    return entries, exits