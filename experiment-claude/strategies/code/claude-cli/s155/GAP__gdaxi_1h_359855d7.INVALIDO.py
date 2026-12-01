import pandas as pd
import numpy as np
import math

# --- Constantes estructurales (no son parámetros libres: son hechos de calendario) ---
ATR_PERIOD = 14          # ventana estándar de ATR, fijada por la propia definición de la idea
HORA_APERTURA_UTC = 7    # apertura de Xetra ~09:00 CET/CEST -> ~07:00 UTC (aprox., sin ajuste DST fino)

PARAM_SPACE = {
    "gap_atr": (0.3, 2.0, "float"),      # tamaño mínimo del hueco bajista, en múltiplos de ATR
    "margen_low": (0.0, 0.6, "float"),   # cuánto debe alejarse el close de su propio low (fracción del rango)
    "hold_bars": (2, 10, "int"),         # barras de 1h que se mantiene la posición tras la entrada
    "stop_atr": (0.5, 3.0, "float"),     # stop de protección, en múltiplos de ATR
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, gap_atr, margen_low, hold_bars, stop_atr):
    hold_bars = int(round(hold_bars))

    tr = _true_range(df)
    atr = tr.rolling(window=ATR_PERIOD, min_periods=ATR_PERIOD).mean()
    # ATR "previo": el conocido hasta la barra anterior (evita usar la propia barra del hueco)
    atr_prev = atr.shift(1)

    # hueco medido en unidades de precio, consistente con las unidades del ATR
    ref_close = df["close"].shift(1)
    gap = df["close"] - ref_close

    rng = df["high"] - df["low"]
    range_frac = pd.Series(
        np.where(rng.values > 0, (df["close"].values - df["low"].values) / np.where(rng.values > 0, rng.values, np.nan), np.nan),
        index=df.index,
    )

    is_first_euro_bar = (df.index.hour == HORA_APERTURA_UTC).astype(float)

    umbral_gap = -gap_atr * atr_prev

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_prev": atr_prev,
            "gap": gap,
            "umbral_gap": umbral_gap,
            "range_frac": range_frac,
            "is_first_euro_bar": pd.Series(is_first_euro_bar, index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_atr, margen_low, hold_bars, stop_atr):
    hold_bars = int(round(hold_bars))
    if hold_bars < 1:
        hold_bars = 1

    ind = indicators(df, gap_atr, margen_low, hold_bars, stop_atr)

    is_first_euro_bar = ind["is_first_euro_bar"].fillna(0).astype(bool)
    cond_a = ind["gap"] <= ind["umbral_gap"]           # hueco bajista relevante
    cond_b = ind["range_frac"] > margen_low             # close alejado de su propio low (absorción)

    first_bar_signal = (
        is_first_euro_bar
        & cond_a.fillna(False)
        & cond_b.fillna(False)
        & ind["atr_prev"].notna()
    )

    # la entrada se ejecuta en la barra SIGUIENTE a la primera barra europea (open de esa barra)
    raw_entry = first_bar_signal.shift(1).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target_idx = -1
    stop_price = -np.inf

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i] and i - 1 >= 0 and not math.isnan(atr_vals[i - 1]):
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = open_[i]
                atr_entry = atr_vals[i - 1]
                stop_price = entry_price - stop_atr * atr_entry
                target_idx = i + hold_bars
        else:
            if i > entry_idx:
                if close[i] <= stop_price:
                    exits[i] = True
                    in_position = False
                elif i >= target_idx:
                    exits[i] = True
                    in_position = False

    # si queda una posición abierta al final de los datos, se fuerza el cierre en la última barra
    if in_position:
        exits[n - 1] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s