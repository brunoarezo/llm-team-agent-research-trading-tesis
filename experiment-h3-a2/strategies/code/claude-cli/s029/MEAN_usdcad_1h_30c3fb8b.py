import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),        # periodo del ATR usado para medir el rango "normal"
    "k": (1.0, 3.5, "float"),        # múltiplo del ATR que define una barra de rango expandido
    "n_media": (5, 40, "int"),       # periodo de la media móvil usada como señal de salida
    "hold_bars": (2, 20, "int"),     # número máximo de barras que se mantiene la posición
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_atr, k, n_media, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    # ATR conocido ANTES del cierre de la barra actual (evita usar el propio
    # rango expandido de la barra t para "normalizar" su propio exceso).
    atr_prev = atr.shift(1)

    range_bar = high - low
    range_safe = range_bar.replace(0.0, np.nan)

    # posición relativa del cierre dentro de su propio rango (0 = mínimo, 1 = máximo)
    pct_close_pos = (close - low) / range_safe

    expansion_ratio = range_bar / atr_prev

    media = close.rolling(window=n_media, min_periods=n_media).mean()

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "atr_prev": atr_prev,
            "range_bar": range_bar,
            "pct_close_pos": pct_close_pos,
            "expansion_ratio": expansion_ratio,
            "media": media,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, k, n_media, hold_bars):
    ind = indicators(df, n_atr, k, n_media, hold_bars)

    low = df["low"]
    close = df["close"]
    media = ind["media"]

    # Barra t: rango muy superior a su ATR previo y cierre en el tercio
    # inferior de su propio rango (exceso a la baja, candidato a reversión alcista).
    is_expanded = ind["expansion_ratio"] > k
    is_lower_third = ind["pct_close_pos"] < (1.0 / 3.0)
    signal_t = (is_expanded & is_lower_third).fillna(False)

    # Barra t+1: no hace un nuevo mínimo por debajo del mínimo de la barra t.
    no_new_low = low >= low.shift(1)

    # entries en la apertura de t+2:
    #   signal_t desplazada 2 barras  ->  la señal ocurrió en t
    #   no_new_low desplazada 1 barra ->  comparación low[t+1] >= low[t], evaluada en t+2
    entries = (signal_t.shift(2).fillna(False) & no_new_low.shift(1).fillna(False))
    entries = entries.fillna(False).astype(bool)
    entries.iloc[:3] = False  # datos insuficientes al inicio de la serie

    n = len(df)
    close_arr = close.to_numpy(copy=True)
    media_arr = media.to_numpy(copy=True)
    entries_arr = entries.to_numpy(copy=True)

    exits_arr = np.zeros(n, dtype=bool)

    position_open = False
    entry_index = -1

    for i in range(n):
        if position_open:
            bars_held = i - entry_index
            media_val = media_arr[i]
            crossed_media = (not np.isnan(media_val)) and (close_arr[i] > media_val)
            if crossed_media or bars_held >= hold_bars:
                exits_arr[i] = True
                position_open = False

        if entries_arr[i] and not position_open:
            position_open = True
            entry_index = i

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits