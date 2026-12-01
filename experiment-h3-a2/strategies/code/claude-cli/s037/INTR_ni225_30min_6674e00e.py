import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),        # ventana para la volatilidad de cierres (ATR "de cierres")
    "k_gap": (0.2, 3.0, "float"),   # múltiplo de ATR que define un hueco "extremo"
    "r_max": (0.5, 5.0, "float"),   # múltiplo de ATR que acota el rango de la primera barra
    "hold_bars": (1, 10, "int"),    # nº de barras que se mantiene la posición como máximo
}


def _session_markers(df):
    """Identifica la primera y segunda barra de cada sesión (cambio de fecha)."""
    dates = pd.Series(df.index.date, index=df.index)
    is_first_bar = dates != dates.shift(1)
    is_first_bar.iloc[0] = True
    is_second_bar = is_first_bar.shift(1).fillna(False).astype(bool)
    return is_first_bar.astype(bool), is_second_bar


def indicators(df, atr_n, k_gap, r_max, hold_bars):
    is_first_bar, is_second_bar = _session_markers(df)

    # Volatilidad "de cierres": media móvil del |cambio de cierre|, conocida
    # ANTES de que abra la barra actual (shift(1)) para no usar la propia
    # barra del hueco al medir su propio umbral.
    close_diff_abs = df["close"].diff().abs()
    atr_close = close_diff_abs.rolling(atr_n, min_periods=atr_n).mean()
    atr_ref = atr_close.shift(1)

    # Hueco de apertura de la primera barra de sesión frente al cierre
    # de la última barra de la sesión previa.
    gap = df["open"] - df["close"].shift(1)

    first_bar_range = df["high"] - df["low"]
    close_minus_open = df["close"] - df["open"]

    cond_gap = gap < (-k_gap * atr_ref)
    cond_close_below_open = df["close"] < df["open"]
    cond_range = first_bar_range <= (r_max * atr_ref)

    first_bar_signal = (
        is_first_bar
        & atr_ref.notna()
        & cond_gap
        & cond_close_below_open
        & cond_range
    )

    # Cierre previo al hueco, alineado a la barra donde se entraría
    # (segunda barra de la sesión = 2 barras después del cierre de referencia).
    ref_close = df["close"].shift(2)

    out = pd.DataFrame(index=df.index)
    out["is_first_bar"] = is_first_bar.astype(float)
    out["is_second_bar"] = is_second_bar.astype(float)
    out["atr_ref"] = atr_ref
    out["gap"] = gap
    out["first_bar_range"] = first_bar_range
    out["close_minus_open"] = close_minus_open
    out["cond_gap"] = cond_gap.astype(float)
    out["cond_close_below_open"] = cond_close_below_open.astype(float)
    out["cond_range"] = cond_range.astype(float)
    out["first_bar_signal"] = first_bar_signal.astype(float)
    out["ref_close"] = ref_close
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, atr_n, k_gap, r_max, hold_bars):
    ind = indicators(df, atr_n, k_gap, r_max, hold_bars)
    first_bar_signal = ind["first_bar_signal"].astype(bool)

    n = len(df)
    close = df["close"].to_numpy()
    ref_close = ind["ref_close"].to_numpy()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    signal_positions = np.flatnonzero(first_bar_signal.to_numpy())

    for pos in signal_positions:
        entry_pos = pos + 1  # abrir en la apertura de la SEGUNDA barra de sesión
        if entry_pos >= n:
            continue

        entries.iloc[entry_pos] = True

        ref = ref_close[entry_pos]
        cap_pos = min(entry_pos + hold_bars, n - 1)

        exit_pos = cap_pos
        if not np.isnan(ref):
            for j in range(entry_pos, cap_pos + 1):
                if close[j] >= ref:
                    exit_pos = j
                    break

        exits.iloc[exit_pos] = True

    return entries, exits