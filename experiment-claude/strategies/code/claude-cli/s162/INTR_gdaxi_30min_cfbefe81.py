import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Patrón horario: reapertura europea en gdaxi (30min) tras noche sin
# desplazamiento -> flujo mecánico de reequilibrio en la primera barra.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "gap_max":  (0.0005, 0.02, "float"),   # umbral de "noche sin hueco" (en fracción, p.ej. 0.01 = 1%)
    "vol_mult": (1.0, 3.0, "float"),       # múltiplo de la mediana de volumen histórico de esa hora
    "lookback": (10, 60, "int"),           # nº de días previos usados para la mediana de volumen
    "hold_bars": (1, 10, "int"),           # nº de barras de 30min que se mantiene la posición
}


def _raw_components(df, lookback):
    """Serie de valores continuos, todos calculables solo con datos ya
    cerrados (sin usar información futura)."""
    day = pd.Series(df.index.normalize(), index=df.index)

    # primera barra de cada día (apertura europea)
    is_open_bar = day.ne(day.shift(1))

    # cierre de la última barra europea del día previo (dato ya conocido
    # cuando empieza el día siguiente: no hay lookahead)
    daily_last_close = df["close"].groupby(day).last()
    prev_close_by_day = daily_last_close.shift(1)
    prev_close = day.map(prev_close_by_day)

    gap_pct = (df["open"] / prev_close - 1.0).abs()

    # mediana de volumen de esa misma hora (barra de apertura) en los
    # `lookback` días anteriores. shift(1) excluye el propio día de la
    # ventana, dejando solo días estrictamente pasados.
    open_bar_volume = df.loc[is_open_bar, "volume"]
    min_periods = max(3, lookback // 3)
    median_vol_open = (
        open_bar_volume.rolling(lookback, min_periods=min_periods).median().shift(1)
    )
    median_vol_full = median_vol_open.reindex(df.index).replace(0, np.nan)

    vol_ratio = df["volume"] / median_vol_full

    bar_return = df["close"] / df["open"] - 1.0

    return is_open_bar, gap_pct, vol_ratio, bar_return


def indicators(df, gap_max, vol_mult, lookback, hold_bars):
    is_open_bar, gap_pct, vol_ratio, bar_return = _raw_components(df, lookback)

    out = pd.DataFrame(index=df.index)
    out["gap_pct"] = gap_pct
    out["vol_ratio"] = vol_ratio
    out["bar_return"] = bar_return
    out["is_open_bar"] = is_open_bar.astype(float)
    return out


def generate_signals(df, gap_max, vol_mult, lookback, hold_bars):
    is_open_bar, gap_pct, vol_ratio, bar_return = _raw_components(df, lookback)

    # Condiciones evaluadas EN la propia barra de apertura, usando solo
    # sus valores ya cerrados (open/close/volume de esa misma barra):
    # esto no es lookahead, es la barra que acaba de completarse.
    cond_gap = gap_pct < gap_max
    cond_vol = vol_ratio > vol_mult
    cond_dir = bar_return > 0

    raw_entries = (is_open_bar & cond_gap & cond_vol & cond_dir).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    raw = raw_entries.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    entry_low = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close[i] < entry_low or bars_in_trade >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                entry_low = np.nan
            continue  # no permitir entrada en la misma barra de salida

        if raw[i]:
            entries_arr[i] = True
            in_position = True
            bars_in_trade = 0
            entry_low = low[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits