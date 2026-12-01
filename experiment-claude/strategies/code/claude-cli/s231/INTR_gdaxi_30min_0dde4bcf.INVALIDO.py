import numpy as np
import pandas as pd
from datetime import time

# ---------------------------------------------------------------------------
# Estrategia: Absorción del desplome de apertura europea en GDAXI
#
# Se opera solo en la primera barra de 30min tras la apertura del contado
# alemán (`hora_apertura`), y solo cuando:
#   1) el hueco de apertura es BAJISTA y supera `gap_min` veces la ATR
#      (umbral escalado por volatilidad, no un porcentaje fijo);
#   2) el tramo nocturno del propio CFD (desde el cierre de contado previo
#      hasta la última barra nocturna cerrada) NO estaba vendiendo, es decir
#      su retorno es >= -`tol_noche` veces la ATR.
#
# Si ambas se cumplen se compra al cierre de esa barra. Se sale a las
# `hold_bars` barras (tenencia intradía acotada) o antes si el precio
# recupera el cierre de contado de la sesión previa (el hueco ya se cobró),
# lo que ocurra primero.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "gap_min": (0.3, 3.0, "float"),   # umbral del hueco bajista, en múltiplos de ATR
    "atr_n": (5, 30, "int"),          # ventana de la ATR (en barras de 30min)
    "tol_noche": (0.0, 2.0, "float"), # tolerancia de debilidad nocturna, en múltiplos de ATR
    "hold_bars": (2, 12, "int"),      # barras máximas en la posición (tenencia intradía)
    "hora_apertura": (7, 11, "int"),  # hora local de apertura del contado alemán
}

# Cierre del contado alemán (Xetra ~17:30 hora local); es constante estructural
# del mercado, no un parámetro libre de optimización.
_HORA_CIERRE_CONTADO = time(17, 30)


def _close_prev_session(df, hora_apertura):
    """Cierre de la última barra de la sesión de contado del día de negociación
    anterior, propagado a todas las barras del día de negociación siguiente
    (incluidas las barras nocturnas previas a la apertura)."""
    idx = df.index
    t = idx.time
    day = idx.normalize()

    hora_apertura_t = time(int(hora_apertura), 0)
    mask_session = (t >= hora_apertura_t) & (t < _HORA_CIERRE_CONTADO)

    session_close = df["close"].where(mask_session)
    daily_last = session_close.groupby(day).last()  # último valor no-nulo por día
    daily_last = daily_last.sort_index()
    prev_daily = daily_last.shift(1)  # cierre de contado del día de negociación anterior

    day_series = pd.Series(day, index=idx)
    close_prev = day_series.map(prev_daily)
    close_prev.index = idx
    return close_prev


def indicators(df, gap_min, atr_n, tol_noche, hold_bars, hora_apertura):
    idx = df.index
    t = idx.time
    hora_apertura_t = time(int(hora_apertura), 0)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(int(atr_n), min_periods=int(atr_n)).mean()
    # ATR de referencia: la conocida al cierre de la última barra ANTERIOR a
    # la barra evaluada, para no mezclar el propio hueco en su umbral.
    atr_ref = atr.shift(1)

    close_prev_session = _close_prev_session(df, hora_apertura)

    is_open_bar = pd.Series(t == hora_apertura_t, index=idx)

    gap = open_ - close_prev_session
    night_return = prev_close - close_prev_session

    gap_threshold = -float(gap_min) * atr_ref
    night_threshold = -float(tol_noche) * atr_ref

    gap_bajista = gap < gap_threshold
    noche_firme = night_return >= night_threshold

    entry_signal = is_open_bar & gap_bajista & noche_firme

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["atr_ref"] = atr_ref
    out["close_prev_session"] = close_prev_session
    out["gap"] = gap
    out["gap_threshold"] = gap_threshold
    out["night_return"] = night_return
    out["night_threshold"] = night_threshold
    out["is_open_bar"] = is_open_bar.astype(float)
    out["gap_bajista"] = gap_bajista.astype(float)
    out["noche_firme"] = noche_firme.astype(float)
    out["entry_signal"] = entry_signal.astype(float)
    return out


def generate_signals(df, gap_min, atr_n, tol_noche, hold_bars, hora_apertura):
    ind = indicators(df, gap_min, atr_n, tol_noche, hold_bars, hora_apertura)

    entries = ind["entry_signal"].fillna(0).astype(bool)
    close = df["close"]
    close_prev_session = ind["close_prev_session"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    target_vals = close_prev_session.to_numpy()
    hold_bars = int(hold_bars)

    for pos in entry_positions:
        target_level = target_vals[pos]
        max_exit_pos = min(pos + hold_bars, n - 1)
        exit_pos = max_exit_pos
        if not np.isnan(target_level):
            for j in range(pos + 1, max_exit_pos + 1):
                if close_vals[j] >= target_level:
                    exit_pos = j
                    break
        exits.iloc[exit_pos] = True

    return entries, exits