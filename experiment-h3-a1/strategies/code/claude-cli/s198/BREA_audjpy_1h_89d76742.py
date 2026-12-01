import pandas as pd
import numpy as np

# --- Constantes de calendario (no son parámetros libres del contrato) ---
# Ventana de sesión asiática: empieza a la hora 0 del día (hora del índice).
ASIA_START_HOUR = 0
# Apertura de Londres/Europa: hora fija en la que empieza la ventana de ruptura.
LONDON_OPEN_HOUR = 9

PARAM_SPACE = {
    "n_asia": (3, 9, "int"),       # ancho en barras de 1h de la ventana asiática
    "comp_k": (0.3, 2.5, "float"), # filtro de compresión: rango_asia < comp_k * ATR24
    "n_win": (1, 6, "int"),        # nº de barras tras la apertura de Londres para validar ruptura
    "tp_k": (0.5, 3.0, "float"),   # objetivo = nivel de ruptura + tp_k * amplitud del rango asiático
    "hold_max": (4, 24, "int"),    # nº máximo de barras de 1h en la posición
}


def _asian_range(df, n_asia):
    """Máximo/mínimo causal del rango asiático, fijo durante el resto del día
    una vez cerrada la ventana asiática. No usa información futura: cummax/
    cummin/ffill solo miran hacia atrás dentro del mismo día calendario."""
    hour = df.index.hour
    asian_mask = (hour >= ASIA_START_HOUR) & (hour < ASIA_START_HOUR + n_asia)
    day = pd.Series(df.index.normalize(), index=df.index)

    high_asian = df["high"].where(asian_mask)
    low_asian = df["low"].where(asian_mask)

    asian_high_cum = high_asian.groupby(day).cummax()
    asian_low_cum = low_asian.groupby(day).cummin()

    asian_high = asian_high_cum.groupby(day).ffill()
    asian_low = asian_low_cum.groupby(day).ffill()

    return asian_high, asian_low, day


def _atr(df, n=24):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=n, min_periods=n).mean()


def _compute(df, n_asia, comp_k, n_win, tp_k, hold_max):
    hour = df.index.hour

    asian_high, asian_low, day = _asian_range(df, n_asia)
    asian_range = asian_high - asian_low
    asian_mid = (asian_high + asian_low) / 2.0

    atr24 = _atr(df, 24)

    in_window = (hour >= LONDON_OPEN_HOUR) & (hour < LONDON_OPEN_HOUR + n_win)
    compression_ok = asian_range < (comp_k * atr24)

    tp_level = asian_high + tp_k * asian_range

    close = df["close"]

    # Primera barra dentro de la ventana europea que rompe el máximo asiático,
    # con filtro de compresión activo (todo evaluado sobre barras cerradas).
    raw_breakout = (in_window & compression_ok & (close > asian_high)).fillna(False)
    breakout_count = raw_breakout.groupby(day).cumsum()
    first_breakout = raw_breakout & (breakout_count == 1)

    return {
        "asian_high": asian_high,
        "asian_low": asian_low,
        "asian_range": asian_range,
        "asian_mid": asian_mid,
        "atr24": atr24,
        "in_window": in_window,
        "compression_ok": compression_ok,
        "tp_level": tp_level,
        "first_breakout": first_breakout,
        "day": day,
    }


def indicators(df, n_asia, comp_k, n_win, tp_k, hold_max):
    c = _compute(df, n_asia, comp_k, n_win, tp_k, hold_max)
    out = pd.DataFrame(
        {
            "asian_high": c["asian_high"],
            "asian_low": c["asian_low"],
            "asian_range": c["asian_range"],
            "asian_mid": c["asian_mid"],
            "atr24": c["atr24"],
            "tp_level": c["tp_level"],
            "in_window": c["in_window"].astype(float),
            "compression_ok": c["compression_ok"].astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_asia, comp_k, n_win, tp_k, hold_max):
    c = _compute(df, n_asia, comp_k, n_win, tp_k, hold_max)

    entries = c["first_breakout"].fillna(False).astype(bool)

    close = df["close"]
    tp_level = c["tp_level"]
    asian_mid = c["asian_mid"]

    take_profit = (close > tp_level).fillna(False)
    invalidation = (close < asian_mid).fillna(False)

    # Salida por tiempo: nº de barras transcurridas desde la última entrada.
    positions = pd.Series(np.arange(len(df)), index=df.index)
    entry_pos = positions.where(entries)
    entry_pos_ffill = entry_pos.ffill()
    bars_since_entry = positions - entry_pos_ffill
    time_exit = (bars_since_entry >= hold_max).fillna(False)

    exits = (take_profit | invalidation | time_exit).fillna(False).astype(bool)

    return entries, exits