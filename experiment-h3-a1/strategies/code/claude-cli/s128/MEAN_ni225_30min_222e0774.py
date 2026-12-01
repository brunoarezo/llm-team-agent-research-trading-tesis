import pandas as pd
import numpy as np

# --- Espacio de parámetros ---------------------------------------------
PARAM_SPACE = {
    "skip_open_bars": (1, 6, "int"),     # barras de 30min a ignorar tras la apertura (evita el hueco)
    "drop_bars": (2, 10, "int"),         # nº de barras cerradas sobre las que se mide la caída
    "drop_atr": (0.5, 3.0, "float"),     # múltiplo de ATR (en % de precio) exigido a la caída
    "atr_n": (5, 30, "int"),             # periodo del ATR
    "hold_bars": (2, 20, "int"),         # nº máximo de barras en la posición
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _bar_index_in_day(df):
    # posición de cada barra dentro de su jornada (0 = primera barra = apertura)
    dates = df.index.normalize()
    return pd.Series(dates, index=df.index).groupby(dates).cumcount()


def indicators(df, skip_open_bars, drop_bars, drop_atr, atr_n, hold_bars):
    close = df["close"]
    low = df["low"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_pct = atr / close  # ATR normalizado como % del precio, comparable a un retorno

    # retorno acumulado de las últimas drop_bars barras cerradas (incluye la barra actual,
    # que ya está cerrada en el momento de generar la señal)
    cumret = close / close.shift(drop_bars) - 1.0

    # mínimo de las drop_bars barras PREVIAS (excluye la barra actual -> sin lookahead)
    prev_min = low.shift(1).rolling(drop_bars, min_periods=drop_bars).min()

    bar_idx = _bar_index_in_day(df)

    # dentro de la sesión de Tokio y ya pasado el bloque de apertura (hueco excluido)
    in_session_after_open = (bar_idx >= skip_open_bars).astype(float)

    # umbral de caída exigido, expresado como retorno negativo
    drop_threshold = -(drop_atr * atr_pct)

    # ¿la barra actual cierra por debajo del mínimo previo?
    breakdown = (close < prev_min).astype(float)

    # nº de barras dentro de la sesión (para depurar salidas por tiempo)
    bars_in_session = bar_idx.astype(float)

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pct": atr_pct,
            "cumret": cumret,
            "drop_threshold": drop_threshold,
            "prev_min": prev_min,
            "bar_idx_in_day": bars_in_session,
            "in_session_after_open": in_session_after_open,
            "breakdown": breakdown,
        },
        index=df.index,
    )
    return out


def generate_signals(df, skip_open_bars, drop_bars, drop_atr, atr_n, hold_bars):
    ind = indicators(df, skip_open_bars, drop_bars, drop_atr, atr_n, hold_bars)

    close = df["close"]

    valid = ind["atr"].notna() & ind["cumret"].notna() & ind["prev_min"].notna()

    in_session_after_open = ind["in_session_after_open"] > 0.5
    drop_condition = ind["cumret"] < ind["drop_threshold"]
    breakdown_condition = close < ind["prev_min"]

    entries = valid & in_session_after_open & drop_condition & breakdown_condition
    entries = entries.fillna(False)

    # --- Salidas: fin de la sesión de Tokio del mismo día, o hold_bars barras tras la entrada ---
    dates = df.index.normalize()
    bar_idx = _bar_index_in_day(df)

    # última barra observada de cada jornada -> cierre de sesión (sin usar información futura:
    # se determina al final, tras recorrer todas las barras ya conocidas del día)
    last_idx_per_day = bar_idx.groupby(dates).transform("max")
    session_close_bar = bar_idx == last_idx_per_day

    # barras transcurridas desde la última entrada (0 en la propia barra de entrada)
    entry_id = entries.cumsum()
    bars_since_entry = pd.Series(np.arange(len(df)), index=df.index)
    bars_since_entry = bars_since_entry.groupby(entry_id).transform(lambda s: s - s.iloc[0])
    hold_exit = (entry_id > 0) & (bars_since_entry >= (hold_bars - 1))

    exits = (hold_exit | session_close_bar) & (entry_id > 0)
    exits = exits.fillna(False)

    return entries, exits