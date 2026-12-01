import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (5, 12, "int"),   # hora (según el índice del feed) de la primera barra de la sesión de contado alemana
    "k_gap": (0.1, 2.0, "float"),      # tamaño mínimo del hueco a la baja, en múltiplos de ATR
    "atr_n": (5, 30, "int"),           # periodo del ATR (en barras de 1h) usado para medir volatilidad típica
    "ma_largo": (20, 200, "int"),      # periodo de la SMA de largo plazo (filtro de tendencia estructural)
    "hold_max": (3, 40, "int"),        # nº máximo de barras en posición si el hueco no se cierra antes
}


def indicators(df, hora_apertura, k_gap, atr_n, ma_largo, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    # --- ATR causal sobre barras de 1h ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    # Volatilidad "típica" conocida ANTES de la barra de apertura (evita que el propio
    # hueco infle el ATR usado para juzgarlo).
    atr_prev = atr.shift(1)

    # --- Filtro de tendencia estructural ---
    sma_largo = close.rolling(ma_largo, min_periods=ma_largo).mean()

    # --- Cierre de la sesión de contado anterior ---
    # Se agrupa por fecha del índice y se toma el último cierre de cada día; al
    # desplazarlo un día se obtiene, para cada fila, el cierre del día de calendario
    # ANTERIOR completo (información ya disponible antes de que empiece el día actual).
    day = pd.Series(df.index.date, index=df.index)
    daily_last_close = close.groupby(day).last()
    prev_day_close_by_day = daily_last_close.shift(1)
    prev_day_close = day.map(prev_day_close_by_day)
    prev_day_close.index = df.index

    # --- Marca de la primera barra de la sesión alemana ---
    is_session_open = (df.index.hour == hora_apertura).astype(int)
    is_session_open = pd.Series(is_session_open, index=df.index)

    gap = open_ - prev_day_close
    gap_threshold = k_gap * atr_prev

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_prev": atr_prev,
            "sma_largo": sma_largo,
            "prev_day_close": prev_day_close,
            "gap": gap,
            "gap_threshold": gap_threshold,
            "is_session_open": is_session_open,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_apertura, k_gap, atr_n, ma_largo, hold_max):
    ind = indicators(df, hora_apertura, k_gap, atr_n, ma_largo, hold_max)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_open_bar = ind["is_session_open"] == 1
    valid = (
        ind["prev_day_close"].notna()
        & ind["atr_prev"].notna()
        & ind["sma_largo"].notna()
    )
    # Hueco a la baja de apertura: la apertura de la primera barra de la sesión
    # queda por debajo del cierre de la sesión anterior en más de k_gap * ATR.
    gap_down = ind["gap"] < -ind["gap_threshold"]
    # No comprar huecos dentro de una tendencia bajista estructural.
    trend_ok = close > ind["sma_largo"]

    signal = (is_open_bar & gap_down & trend_ok & valid).to_numpy()
    prev_day_close_arr = ind["prev_day_close"].to_numpy()
    close_arr = close.to_numpy()

    in_position = False
    entry_start = None
    entry_ref_close = None

    for idx in range(n):
        if not in_position:
            if signal[idx] and idx + 1 < n:
                # Entrada en la apertura de la barra siguiente al cierre de la
                # primera barra de la sesión.
                entries.iat[idx + 1] = True
                in_position = True
                entry_start = idx + 1
                entry_ref_close = prev_day_close_arr[idx]
        else:
            bars_since_entry = idx - entry_start + 1
            recovered = close_arr[idx] >= entry_ref_close
            if recovered or bars_since_entry >= hold_max:
                exits.iat[idx] = True
                in_position = False
                entry_start = None
                entry_ref_close = None

    return entries, exits