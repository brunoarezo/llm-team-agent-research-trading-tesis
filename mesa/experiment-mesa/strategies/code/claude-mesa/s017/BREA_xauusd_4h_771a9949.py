import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k_block": (2, 8, "int"),
    "buf": (0.05, 0.6, "float"),
    "m_target": (0.3, 3.0, "float"),
    "s_stop": (0.5, 4.0, "float"),
}


def _compute_core(df, k_block, buf):
    """Calcula los acumuladores causales comunes a indicators() y generate_signals()."""
    k_block = int(round(k_block))

    idx = df.index
    hour = idx.hour.to_numpy()
    dow = idx.dayofweek.to_numpy()

    # Barra operable: todo salvo la de las 00:00 (no se opera ni cuenta).
    operable = (hour != 0)

    # Semana de broker: coincide con la semana ISO (lunes a domingo).
    iso = idx.isocalendar()
    week_id = (iso["year"].to_numpy().astype(np.int64) * 100
               + iso["week"].to_numpy().astype(np.int64))

    operable_series = pd.Series(operable.astype(int), index=idx)
    week_series = pd.Series(week_id, index=idx)

    # Conteo acumulado INCLUYENDO la barra actual si es operable.
    cum_operable = operable_series.groupby(week_series).cumsum().to_numpy()

    # n_sem: barras operables ya CERRADAS antes de la barra actual (causal).
    n_sem = cum_operable - operable.astype(int)

    # pos_in_week (1-based) solo tiene sentido en barras operables.
    pos_in_week = cum_operable

    high = df["high"].to_numpy()

    # Fuente del bloque ORH: high de la barra si es operable y pos_in_week <= k_block,
    # si no, -inf (neutro para el maximo acumulado, nunca contamina el resultado).
    block_src = np.where(operable & (pos_in_week <= k_block), high, -np.inf)
    block_src_series = pd.Series(block_src, index=idx)
    running_block_max = block_src_series.groupby(week_series).cummax().to_numpy()

    # orh_sem solo queda definido desde n_sem == k_block + 1 en adelante, y congelado
    # despues (el valor acumulado ya no cambia porque solo se alimenta con pos<=k_block).
    defined_mask = (n_sem >= (k_block + 1)) & np.isfinite(running_block_max)
    orh_sem = np.where(defined_mask, running_block_max, np.nan)

    # ATR60 causal: rango verdadero medio de las ultimas 60 barras de 4h ya cerradas,
    # incluida la actual (ventana constante, sin asomarse al futuro).
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    prev_close = pd.Series(close, index=idx).shift(1).to_numpy()

    tr1 = high - low
    tr2 = np.abs(high - prev_close)
    tr3 = np.abs(low - prev_close)
    tr = np.nanmax(np.vstack([tr1, tr2, tr3]), axis=0)
    tr_series = pd.Series(tr, index=idx)
    atr60 = tr_series.rolling(60, min_periods=60).mean().to_numpy()

    return {
        "dow": dow,
        "hour": hour,
        "operable": operable,
        "week_id": week_id,
        "n_sem": n_sem,
        "orh_sem": orh_sem,
        "atr60": atr60,
        "close": close,
    }


def indicators(df, k_block, buf, m_target, s_stop):
    core = _compute_core(df, k_block, buf)

    entry_threshold = core["orh_sem"] + buf * core["atr60"]
    entry_threshold = np.where(np.isnan(core["orh_sem"]), np.nan, entry_threshold)

    out = pd.DataFrame(
        {
            "n_sem": core["n_sem"],
            "orh_sem": core["orh_sem"],
            "atr60": core["atr60"],
            "entry_threshold": entry_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_block, buf, m_target, s_stop):
    core = _compute_core(df, k_block, buf)

    dow = core["dow"]
    hour = core["hour"]
    operable = core["operable"]
    week_id = core["week_id"]
    orh_sem = core["orh_sem"]
    atr60 = core["atr60"]
    close = core["close"]

    entry_threshold = orh_sem + buf * atr60
    entry_threshold = np.where(np.isnan(orh_sem), np.nan, entry_threshold)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = 0.0
    entry_atr = 0.0
    entry_week = None
    bars_held = 0
    entries_count = 0
    current_week = week_id[0] if n > 0 else None

    for i in range(n):
        wk = week_id[i]
        if wk != current_week:
            current_week = wk
            entries_count = 0

        if in_pos:
            if operable[i]:
                bars_held += 1
                c = close[i]
                target_hit = c > (entry_price + m_target * entry_atr)
                stop_hit = c < (entry_price - s_stop * entry_atr)
                forced_time = (dow[i] == 4) and (hour[i] == 20)
                week_changed = (wk != entry_week)
                time_stop = bars_held >= 12

                if target_hit or stop_hit or forced_time or week_changed or time_stop:
                    exits[i] = True
                    in_pos = False
                    entry_price = 0.0
                    entry_atr = 0.0
                    entry_week = None
                    bars_held = 0
            # barra no operable (00:00): no se evalua, se difiere a la siguiente operable.
        else:
            if operable[i]:
                thr = entry_threshold[i]
                if not np.isnan(thr):
                    c = close[i]
                    friday_block = (dow[i] == 4) and (hour[i] >= 12)
                    if (c > thr) and (entries_count < 2) and (not friday_block):
                        a = atr60[i]
                        if not np.isnan(a):
                            entries[i] = True
                            in_pos = True
                            entry_price = c
                            entry_atr = a
                            entry_week = wk
                            bars_held = 0
                            entries_count += 1

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s