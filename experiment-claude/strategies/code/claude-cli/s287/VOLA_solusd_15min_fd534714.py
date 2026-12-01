import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_liq": (0.5, 3.0, "float"),
    "k_vol": (1.0, 3.0, "float"),
    "k_obj": (0.5, 3.0, "float"),
    "k_stop": (0.5, 3.0, "float"),
}


def indicators(df, atr_n, k_liq, k_vol, k_obj, k_stop):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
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

    # atr y vol_med calculados HASTA la barra anterior (sin incluir la actual)
    atr = true_range.rolling(atr_n, min_periods=atr_n).mean().shift(1)
    vol_med = volume.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    # barra de capitulación: caída fuerte + volumen disparado
    range_down = open_ - close
    is_capitulation = (range_down > k_liq * atr) & (close < open_) & (volume > k_vol * vol_med)

    # confirmación de absorción: la barra SIGUIENTE a la de capitulación cierra
    # por encima de su propio punto medio. Se evalúa sobre barra ya cerrada:
    # confirm_bar es la barra actual, y mira si la barra ANTERIOR fue capitulación.
    midpoint = (high + low) / 2.0
    confirm_close_above_mid = close > midpoint

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["vol_med"] = vol_med
    out["range_down"] = range_down
    out["is_capitulation"] = is_capitulation
    out["midpoint"] = midpoint
    out["confirm_close_above_mid"] = confirm_close_above_mid
    return out


def generate_signals(df, atr_n, k_liq, k_vol, k_obj, k_stop):
    ind = indicators(df, atr_n, k_liq, k_vol, k_obj, k_stop)

    is_capitulation = ind["is_capitulation"]
    confirm_close_above_mid = ind["confirm_close_above_mid"]
    atr = ind["atr"]

    # Barra de confirmación: la barra ANTERIOR fue capitulación y ESTA barra
    # (ya cerrada) confirma absorción cerrando por encima de su punto medio.
    confirmation_bar = is_capitulation.shift(1).fillna(False) & confirm_close_above_mid

    # La entrada se ejecuta en la apertura de la barra POSTERIOR a la barra
    # de confirmación (que ya está cerrada), es decir, un shift(1) adicional.
    entries = confirmation_bar.shift(1).fillna(False)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    entry_price = close.where(entries).ffill()
    entry_atr = atr.where(entries).ffill()

    # niveles objetivo y stop en función del precio/ATR vigentes al momento
    # de la entrada, propagados hacia adelante mientras la posición está abierta
    target_level = entry_price + k_obj * entry_atr
    stop_level = entry_price - k_stop * entry_atr

    hit_target = high >= target_level
    hit_stop = low <= stop_level

    # contador de barras desde la última entrada, para el límite de tiempo (hold_max)
    hold_max = 40  # constante fija (no es parámetro libre: no altera señales por sí sola)
    entry_idx = pd.Series(np.where(entries, np.arange(len(df)), np.nan), index=df.index).ffill()
    bars_since_entry = pd.Series(np.arange(len(df)), index=df.index) - entry_idx
    hit_time = bars_since_entry >= hold_max

    raw_exit = hit_target | hit_stop | hit_time
    # Solo es una salida válida cuando hay una entrada previa activa (evita
    # señales de salida antes de la primera entrada)
    has_open_position = entry_idx.notna()
    exits = raw_exit & has_open_position

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits