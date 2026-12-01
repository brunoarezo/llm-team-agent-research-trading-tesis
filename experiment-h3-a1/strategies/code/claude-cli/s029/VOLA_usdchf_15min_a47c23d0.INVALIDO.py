import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k1_compresion": (0.3, 1.5, "float"),
    "k2_volumen": (0.5, 3.0, "float"),
    "k3_objetivo": (0.5, 3.0, "float"),
    "atr_window": (20, 200, "int"),
    "vol_avg_window": (5, 60, "int"),
}


def _rango_nocturno(df):
    """
    Calcula, de forma causal (sin usar información futura), el máximo y el
    mínimo del rango nocturno (23:00-07:00) y los propaga hacia adelante
    durante el resto de la sesión del día siguiente.
    """
    hour = df.index.hour
    is_night = (hour >= 23) | (hour < 7)

    # Las barras entre 23:00 y 23:45 pertenecen, en términos de sesión,
    # al día de negociación SIGUIENTE (el que abre a las 07:00).
    base_date = df.index.normalize()
    shifted_date = base_date + pd.Timedelta(days=1)
    session_date = pd.Series(
        np.where(is_night, shifted_date.values, base_date.values), index=df.index
    )

    high_masked = df["high"].where(is_night)
    low_masked = df["low"].where(is_night)

    # cummax/cummin: solo mira hacia atrás dentro de cada sesión -> causal.
    night_high_cum = high_masked.groupby(session_date).cummax()
    night_low_cum = low_masked.groupby(session_date).cummin()

    # ffill: propaga el último valor nocturno conocido hacia las barras del
    # día (nunca hacia atrás), así que sigue sin usar información futura.
    night_high = night_high_cum.groupby(session_date).ffill()
    night_low = night_low_cum.groupby(session_date).ffill()

    return night_high, night_low


def indicators(df, k1_compresion, k2_volumen, k3_objetivo, atr_window, vol_avg_window):
    night_high, night_low = _rango_nocturno(df)
    night_mid = (night_high + night_low) / 2.0
    amplitude = night_high - night_low

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_proxy = tr.rolling(atr_window, min_periods=atr_window).mean()

    volume_avg = df["volume"].rolling(vol_avg_window, min_periods=vol_avg_window).mean()

    target_level = night_high + k3_objetivo * amplitude

    out = pd.DataFrame(index=df.index)
    out["night_high"] = night_high
    out["night_low"] = night_low
    out["night_mid"] = night_mid
    out["range_amplitude"] = amplitude
    out["atr_proxy"] = atr_proxy
    out["volume_avg"] = volume_avg
    out["target_level"] = target_level
    out["compression_threshold"] = k1_compresion * atr_proxy
    out["volume_threshold"] = k2_volumen * volume_avg
    return out


def generate_signals(df, k1_compresion, k2_volumen, k3_objetivo, atr_window, vol_avg_window):
    ind = indicators(
        df,
        k1_compresion=k1_compresion,
        k2_volumen=k2_volumen,
        k3_objetivo=k3_objetivo,
        atr_window=atr_window,
        vol_avg_window=vol_avg_window,
    )

    hour = df.index.hour
    minute = df.index.minute

    entry_window = (hour >= 7) & (hour < 10)

    breakout = df["close"] > ind["night_high"]
    compression_ok = ind["range_amplitude"] < ind["compression_threshold"]
    volume_ok = df["volume"] > ind["volume_threshold"]

    entries = entry_window & breakout & compression_ok & volume_ok
    entries = entries.fillna(False)

    time_exit = (hour == 16) & (minute == 0)
    stop_exit = df["close"] < ind["night_mid"]
    target_exit = df["close"] >= ind["target_level"]

    exits = time_exit | stop_exit | target_exit
    exits = exits.fillna(False)

    return entries, exits