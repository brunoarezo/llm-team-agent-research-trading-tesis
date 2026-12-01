import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Provision de liquidez tras agotamiento de tics en XTIUSD 2h
# Compra del cierre de capitulacion con actividad extrema (volumen/tics) y
# rango ya contraido en la barra siguiente (confirmacion), entrando en la
# apertura de la barra posterior a la confirmacion.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_ref": (20, 120, "int"),        # ventana de referencia para percentil de tics y ATR
    "pct_tics": (0.80, 0.98, "float"),  # percentil minimo de actividad (volumen/tics) exigido
    "k_rango": (1.2, 3.5, "float"),     # multiplo del ATR que debe superar el rango de la barra de capitulacion
    "close_decil": (0.05, 0.35, "float"),  # posicion maxima del cierre dentro del rango high-low (decil inferior)
    "hold_bars": (3, 20, "int"),        # numero maximo de barras de 2h en la posicion (salida por tiempo)
}


def _true_range(high, low, close):
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _rolling_pct_rank(series, window):
    # Percentil (causal) del ultimo valor de la ventana respecto a la propia
    # ventana trailing: solo usa datos ya conocidos hasta la barra actual.
    def _last_rank(x):
        return (x <= x[-1]).mean()

    return series.rolling(window=window, min_periods=window).apply(_last_rank, raw=True)


def indicators(df, n_ref, pct_tics, k_rango, close_decil, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    range_ = (high - low).replace(0.0, np.nan)
    tr = _true_range(high, low, close)
    atr = tr.rolling(window=n_ref, min_periods=n_ref).mean()

    range_ratio = range_ / atr
    close_pos = (close - low) / range_
    ret = close.pct_change()
    vol_rank = _rolling_pct_rank(volume, n_ref)

    cond1 = vol_rank >= pct_tics
    cond2 = (close_pos <= close_decil) & (ret < 0)
    cond3 = range_ratio >= k_rango
    capitulation = (cond1 & cond2 & cond3).fillna(False)

    confirmation = (capitulation.shift(1).fillna(False)) & (range_ < range_.shift(1))
    confirmation = confirmation.fillna(False)

    mid_raw = ((high + low) / 2.0).where(capitulation)
    low_raw = low.where(capitulation)

    out = pd.DataFrame(index=df.index)
    out["vol_rank"] = vol_rank
    out["atr"] = atr
    out["range_ratio"] = range_ratio
    out["close_pos"] = close_pos
    out["ret"] = ret
    out["capitulation"] = capitulation.astype(float)
    out["confirmation"] = confirmation.astype(float)
    out["mid_raw"] = mid_raw
    out["low_raw"] = low_raw
    return out


def generate_signals(df, n_ref, pct_tics, k_rango, close_decil, hold_bars):
    ind = indicators(df, n_ref, pct_tics, k_rango, close_decil, hold_bars)

    confirmation = ind["confirmation"].astype(bool)

    # Entrada en la apertura de la barra posterior a la confirmacion (B+1).
    entries = confirmation.shift(1).fillna(False)

    # Nivel medio y minimo de la barra de capitulacion B, alineados a la
    # barra de entrada (B esta 2 barras antes de la entrada) y propagados
    # hacia adelante de forma causal mientras dure la operacion.
    target_mid = ind["mid_raw"].shift(2).ffill()
    stop_low = ind["low_raw"].shift(2).ffill()

    close = df["close"]
    exit_target = (close > target_mid).fillna(False)
    exit_stop = (close < stop_low).fillna(False)

    # Salida por tiempo: hold_bars barras despues de cada entrada.
    exit_time = pd.Series(False, index=df.index)
    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    for p in entry_positions:
        target_pos = p + int(hold_bars)
        if target_pos < n:
            exit_time.iloc[target_pos] = True

    exits = (exit_target | exit_stop | exit_time).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits