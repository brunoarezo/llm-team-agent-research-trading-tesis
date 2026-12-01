import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_low_bars": (10, 120, "int"),
    "penetration_atr": (0.05, 1.0, "float"),
    "recovery_bars": (1, 8, "int"),
    "vol_mult": (0.5, 3.0, "float"),
    "hold_bars": (3, 48, "int"),
}


def indicators(df, lookback_low_bars, penetration_atr, recovery_bars, vol_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(24, min_periods=24).mean()

    # Nivel de referencia L: mínimo de lookback_low_bars barras cerradas,
    # excluyendo las recovery_bars barras más recientes (fijado ANTES del barrido).
    shifted_low = low.shift(recovery_bars)
    L = shifted_low.rolling(lookback_low_bars, min_periods=lookback_low_bars).min()

    # Barrido: mínimo de las últimas recovery_bars barras cerradas (incluye la actual).
    sweep_low = low.rolling(recovery_bars, min_periods=recovery_bars).min()
    # Proxy del volumen de la barra de perforación: máximo de volumen en esa misma ventana.
    sweep_vol = volume.rolling(recovery_bars, min_periods=recovery_bars).max()

    vol_mean48 = volume.rolling(48, min_periods=48).mean()

    penetration_level = L - penetration_atr * atr
    vol_threshold = vol_mult * vol_mean48

    out = pd.DataFrame(
        {
            "atr": atr,
            "L": L,
            "sweep_low": sweep_low,
            "sweep_vol": sweep_vol,
            "vol_mean48": vol_mean48,
            "penetration_level": penetration_level,
            "vol_threshold": vol_threshold,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback_low_bars, penetration_atr, recovery_bars, vol_mult, hold_bars):
    ind = indicators(df, lookback_low_bars, penetration_atr, recovery_bars, vol_mult, hold_bars)

    close = df["close"]
    L = ind["L"]
    atr = ind["atr"]
    sweep_low = ind["sweep_low"]
    penetration_level = ind["penetration_level"]
    sweep_vol = ind["sweep_vol"]
    vol_threshold = ind["vol_threshold"]

    swept = sweep_low < penetration_level
    vol_ok = sweep_vol > vol_threshold
    recovered = close > L

    valid = L.notna() & atr.notna() & sweep_low.notna() & sweep_vol.notna() & vol_threshold.notna()

    entry_signal = swept & vol_ok & recovered & valid

    # La señal se calcula con la barra cerrada t; la entrada se ejecuta en la
    # apertura de la barra t+1 -> desplazamos una posición hacia adelante.
    cand_entry = entry_signal.shift(1).fillna(False).astype(bool)

    # Niveles de referencia (calculados en la barra de la señal, t) desplazados
    # igual que la señal, para usarlos al momento de ejecutar/mantener la posición.
    sig_L = L.shift(1)
    sig_atr = atr.shift(1)
    sig_sweep_low = sweep_low.shift(1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cand_vals = cand_entry.to_numpy()
    close_vals = close.to_numpy()
    sig_L_vals = sig_L.to_numpy()
    sig_atr_vals = sig_atr.to_numpy()
    sig_sweep_low_vals = sig_sweep_low.to_numpy()

    in_pos = False
    entry_i = -1
    target = np.nan
    invalid = np.nan

    for i in range(n):
        if not in_pos:
            if cand_vals[i] and not (
                np.isnan(sig_L_vals[i]) or np.isnan(sig_atr_vals[i]) or np.isnan(sig_sweep_low_vals[i])
            ):
                in_pos = True
                entries.iat[i] = True
                entry_i = i
                target = sig_L_vals[i] + 1.0 * sig_atr_vals[i]
                invalid = sig_sweep_low_vals[i] - 0.25 * sig_atr_vals[i]
        else:
            bars_held = i - entry_i
            hit_target = close_vals[i] > target
            hit_invalid = close_vals[i] < invalid
            hit_time = bars_held >= hold_bars
            if hit_target or hit_invalid or hit_time:
                exits.iat[i] = True
                in_pos = False

    return entries, exits