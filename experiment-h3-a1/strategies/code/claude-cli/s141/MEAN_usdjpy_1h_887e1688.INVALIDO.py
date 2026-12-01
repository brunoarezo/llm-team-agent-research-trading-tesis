import pandas as pd
import numpy as np

# Constantes fijas del modelo (no son parámetros libres porque no describen
# un grado de libertad económico adicional, sino una convención de mercado
# o una elección de diseño ya cubierta por los parámetros libres):
#   - Apertura del contado de Tokio ~ 00:00 UTC (09:00 JST). Se asume que el
#     índice del DataFrame viene en UTC, convención habitual de los feeds de FX.
#   - ATR con ventana de 24 barras de 1h (una sesión completa), tal como pide la idea.
#   - Ventana de referencia de volumen "normal": 120 barras (~5 días).
#   - Múltiplo de ATR para la invalidación por stop: 1.0 (la idea distingue
#     "inventario" de "información"; un stop más ajustado que la propia caída
#     medida en r_tok no aportaría un grado de libertad nuevo).
TOKYO_OPEN_HOUR = 0
ATR_PERIOD = 24
VOL_BASELINE_WINDOW = 120
STOP_ATR = 1.0

PARAM_SPACE = {
    "tok_bars": (1, 6, "int"),
    "umbral_atr": (0.2, 2.0, "float"),
    "ma_n": (10, 100, "int"),
    "vol_max": (0.5, 2.5, "float"),
    "hold_bars": (2, 12, "int"),
}


def _tokyo_segment_flags(df, tok_bars):
    """Devuelve (tok_open_flag, seg_end_flag), ambas Series booleanas.

    tok_open_flag: True en la barra que abre el contado de Tokio.
    seg_end_flag:  True en la última barra del tramo de Tokio (tok_bars
                   barras después de la apertura, incluida esta). Se
                   construye desplazando tok_open_flag hacia ADELANTE en el
                   tiempo (shift positivo), por lo que solo usa información
                   ya conocida en cada barra.
    """
    hours = df.index.hour
    tok_open_flag = pd.Series(hours == TOKYO_OPEN_HOUR, index=df.index)
    seg_end_flag = tok_open_flag.shift(tok_bars - 1, fill_value=False).astype(bool)
    return tok_open_flag, seg_end_flag


def indicators(df, tok_bars, umbral_atr, ma_n, vol_max, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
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
    atr = tr.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    _, seg_end_flag = _tokyo_segment_flags(df, tok_bars)

    # En la barra de fin de tramo, la ventana rolling de tamaño tok_bars que
    # termina en esa misma barra coincide exactamente con el tramo de Tokio
    # (posiciones 0..tok_bars-1 desde la apertura). Todo esto solo usa datos
    # ya cerrados hasta la barra actual.
    seg_open = open_.shift(tok_bars - 1)          # apertura del tramo, leída en la barra de cierre del tramo
    seg_close = close                              # cierre del tramo = cierre de la barra actual (si es fin de tramo)
    seg_low = low.rolling(tok_bars, min_periods=tok_bars).min()
    seg_volmean = volume.rolling(tok_bars, min_periods=tok_bars).mean()
    # Línea base de actividad "normal": media de volumen de las 120 barras
    # previas a la APERTURA del tramo (para no contaminarla con el propio tramo).
    vol_baseline = (
        volume.rolling(VOL_BASELINE_WINDOW, min_periods=VOL_BASELINE_WINDOW)
        .mean()
        .shift(tok_bars)
    )

    r_tok_raw = (seg_close - seg_open) / atr
    vol_ratio_raw = seg_volmean / vol_baseline

    r_tok = r_tok_raw.where(seg_end_flag)
    seg_low_end = seg_low.where(seg_end_flag)
    vol_ratio = vol_ratio_raw.where(seg_end_flag)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma"] = ma
    out["seg_end_flag"] = seg_end_flag
    out["r_tok"] = r_tok
    out["seg_low"] = seg_low_end
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, tok_bars, umbral_atr, ma_n, vol_max, hold_bars):
    ind = indicators(df, tok_bars, umbral_atr, ma_n, vol_max, hold_bars)
    close = df["close"]

    # Los valores calculados al cierre del tramo de Tokio se trasladan una
    # barra hacia adelante: la entrada se evalúa en el cierre de la PRIMERA
    # barra posterior al tramo (ya en horario de Londres), tal como pide la idea.
    r_tok_entry = ind["r_tok"].shift(1)
    seg_low_entry = ind["seg_low"].shift(1)
    vol_ratio_entry = ind["vol_ratio"].shift(1)
    atr_entry = ind["atr"].shift(1)
    ma_now = ind["ma"]

    cond_a = r_tok_entry < -umbral_atr          # (a) caída mecánica del tramo de Tokio
    cond_b = close > ma_now                      # (b) no es una tendencia bajista dominante
    cond_c = vol_ratio_entry < vol_max            # (c) actividad de tics NO excepcional (inventario, no noticia)

    entries = (cond_a & cond_b & cond_c).fillna(False)

    # Salida por invalidación: cierre por debajo del mínimo del tramo de
    # Tokio menos STOP_ATR veces el ATR. El nivel de stop solo se mantiene
    # vivo durante la ventana de hold_bars posterior a cada entrada.
    stop_level_raw = seg_low_entry - STOP_ATR * atr_entry
    stop_level = stop_level_raw.where(entries).ffill(limit=hold_bars)
    stop_hit = (close < stop_level).fillna(False)

    # Salida por horizonte fijo: hold_bars barras después de la entrada.
    timed_exit = entries.shift(hold_bars, fill_value=False)

    exits = (timed_exit | stop_hit).fillna(False)

    return entries, exits