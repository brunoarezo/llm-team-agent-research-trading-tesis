import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_disp": (5, 30, "int"),        # barras para medir desplazamiento y ATR
    "k_thresh": (0.5, 4.0, "float"),  # umbral de desplazamiento anómalo (en unidades de ATR)
    "vol_lookback": (10, 40, "int"),  # sesiones previas para la mediana de volumen del fix
    "m_hold": (1, 12, "int"),         # barras máximas en posición tras la entrada
    "session_end_hour": (16, 23, "int"),  # hora (misma tz del índice) del cierre obligatorio de sesión
}


def _fix_bar_mask(df):
    # Una barra de 30min "cierra" en el fix si su timestamp de cierre cae
    # exactamente en 15:00 (fix de NY para el oro). Asumimos que el índice
    # representa la apertura de la barra, por lo que el cierre = index + 30min.
    close_time = df.index + pd.Timedelta(minutes=30)
    return (close_time.hour == 15) & (close_time.minute == 0)


def indicators(df, n_disp, k_thresh, vol_lookback, m_hold, session_end_hour):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(window=n_disp, min_periods=n_disp).mean()

    ref_close = close.shift(n_disp)
    displacement = (close - ref_close) / atr.replace(0, np.nan)

    is_fix_bar = _fix_bar_mask(df)

    # Mediana de volumen en barras de fix anteriores (misma hora), sin usar
    # la barra actual ni sesiones futuras.
    vol_fix = volume[is_fix_bar]
    vol_median_prior = vol_fix.shift(1).rolling(
        window=vol_lookback, min_periods=vol_lookback
    ).median()

    vol_median_full = pd.Series(np.nan, index=df.index)
    vol_median_full.loc[vol_median_prior.index] = vol_median_prior.values

    close_time = df.index + pd.Timedelta(minutes=30)
    hour_of_close = pd.Series(close_time.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["displacement"] = displacement
    out["ref_close"] = ref_close
    out["is_fix_bar"] = is_fix_bar.astype(float)
    out["vol_median_fix"] = vol_median_full
    out["fix_volume"] = volume.where(is_fix_bar)
    out["hour_of_close"] = hour_of_close.astype(float)
    return out


def generate_signals(df, n_disp, k_thresh, vol_lookback, m_hold, session_end_hour):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, n_disp, k_thresh, vol_lookback, m_hold, session_end_hour)
    is_fix_bar = ind["is_fix_bar"].astype(bool)
    displacement = ind["displacement"]
    ref_close = ind["ref_close"]
    vol_median_fix = ind["vol_median_fix"]

    anomalous_drop = displacement < -k_thresh
    volume_spike = volume > vol_median_fix

    fix_signal = is_fix_bar & anomalous_drop & volume_spike
    fix_signal = fix_signal.fillna(False)

    # Entrada en la apertura de la barra siguiente a la barra del fix.
    entries = fix_signal.shift(1, fill_value=False).astype(bool)

    # Referencia de "close previo al desplazamiento" asociada a cada entrada,
    # propagada (ffill) mientras dure la posición para chequear recuperación.
    ref_at_fix = ref_close.where(fix_signal)
    entry_ref = ref_at_fix.shift(1)
    entry_ref_ffill = entry_ref.ffill()

    recovery_exit = (close >= entry_ref_ffill) & entry_ref_ffill.notna()

    time_exit = entries.shift(m_hold, fill_value=False).astype(bool)

    close_time = df.index + pd.Timedelta(minutes=30)
    session_cutoff_exit = pd.Series(close_time.hour >= session_end_hour, index=df.index)

    exits = (recovery_exit | time_exit | session_cutoff_exit).fillna(False).astype(bool)

    entries = entries.fillna(False).astype(bool)

    return entries, exits