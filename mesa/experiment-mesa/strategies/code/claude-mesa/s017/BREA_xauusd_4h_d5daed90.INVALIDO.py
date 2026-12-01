import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Oro 4h: ruptura del rango de arranque de semana de broker (xauusd, 4h)
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "k_block": (2, 8, "int"),
    "buf": (0.02, 0.6, "float"),
    "m_target": (0.2, 4.0, "float"),
    "s_stop": (0.3, 5.0, "float"),
}


def _week_id(index):
    iso = index.isocalendar()
    return (iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)).values


def indicators(df, k_block, buf, m_target, s_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # barra "operable": se excluye la barra de las 00:00 (medianoche broker)
    operable = pd.Series(df.index.hour != 0, index=df.index)

    week_id = pd.Series(_week_id(df.index), index=df.index)

    # ATR60 (ventana constante, sin usar informacion futura)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr60 = tr.rolling(60, min_periods=60).mean()

    # ranking de barras operables dentro de cada semana de broker
    op_int = operable.astype(int)
    op_rank = op_int.groupby(week_id).cumsum()
    total_op = op_int.groupby(week_id).transform("sum")
    bars_from_end = total_op - op_rank  # 0 = ultima barra operable de la semana

    # ORH_semana: maximo de las primeras k_block barras operables de la semana
    mask_block = operable & (op_rank <= k_block)
    block_high = high.where(mask_block)
    orh = block_high.groupby(week_id).transform("max")

    out = pd.DataFrame(index=df.index)
    out["operable"] = operable.astype(float)
    out["week_id"] = week_id.astype(float)
    out["op_rank"] = op_rank.astype(float)
    out["bars_from_end"] = bars_from_end.astype(float)
    out["atr60"] = atr60
    out["orh"] = orh
    out["entry_threshold"] = orh + buf * atr60
    out["target_mult"] = float(m_target)
    out["stop_mult"] = float(s_stop)
    return out


def generate_signals(df, k_block, buf, m_target, s_stop):
    ind = indicators(df, k_block, buf, m_target, s_stop)

    close = df["close"].values
    operable = ind["operable"].values
    week_id = ind["week_id"].values
    op_rank = ind["op_rank"].values
    bars_from_end = ind["bars_from_end"].values
    atr60 = ind["atr60"].values
    orh = ind["orh"].values
    entry_threshold = ind["entry_threshold"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entries_this_week = 0
    current_week = None

    for i in range(n):
        wk = week_id[i]
        if wk != current_week:
            current_week = wk
            entries_this_week = 0

        if not operable[i]:
            # las barras de las 00:00 nunca se evaluan: cualquier resolucion
            # queda diferida hasta la proxima barra operable (04:00)
            continue

        if in_position:
            exit_now = False
            if close[i] > entry_price + m_target * atr60[i]:
                exit_now = True
            elif close[i] < entry_price - s_stop * atr60[i]:
                exit_now = True
            elif bars_from_end[i] == 0:
                # cierre forzoso: ultima barra operable de la semana de broker
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_price = np.nan
            continue

        # sin posicion abierta: evaluar condiciones de entrada
        if entries_this_week >= 2:
            continue
        if op_rank[i] <= k_block:
            continue
        if bars_from_end[i] <= 2:
            # prohibidas las entradas en las tres ultimas barras operables
            continue
        if np.isnan(entry_threshold[i]):
            continue
        if close[i] > entry_threshold[i]:
            entries[i] = True
            in_position = True
            entry_price = close[i]
            entries_this_week += 1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits