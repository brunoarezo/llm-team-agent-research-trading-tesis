import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "racha_r": (1, 5, "int"),
    "caida_atr": (0.1, 0.8, "float"),
    "atr_dias": (5, 60, "int"),
    "salida_barras": (1, 20, "int"),
}


def _build_daily_structures(df):
    """Construye, sin usar nunca datos futuros, las estructuras diarias
    necesarias: rango diario (high-low) por dia YA CERRADO, el cierre de la
    barra ancla (22:45 del broker, ultima barra del contado) por dia, el
    numero de barra dentro de cada jornada y la lista de timestamps de cada
    dia ordenada cronologicamente (para ubicar la barra de salida)."""
    date_arr = df.index.date

    # Rango diario (high - low) de cada dia con datos. Solo se usa, mas
    # adelante, desplazado un dia hacia atras (shift(1)) para construir el
    # ATR con dias YA CERRADOS.
    daily_hl = df.groupby(date_arr).agg(day_high=("high", "max"), day_low=("low", "min"))
    daily_range = (daily_hl["day_high"] - daily_hl["day_low"]).sort_index()

    # Barra ancla = ultima barra de la sesion de contado, por RELOJ (22:45
    # del broker), no por conteo de posicion dentro del dia.
    anchor_mask = (df.index.hour == 22) & (df.index.minute == 45)
    anchor_df = df.loc[anchor_mask]
    anchor_dates = np.array([ts.date() for ts in anchor_df.index])

    closes = pd.Series(anchor_df["close"].values, index=anchor_dates).sort_index()
    anchor_ts_by_date = pd.Series(anchor_df.index, index=anchor_dates).sort_index()

    # Numero de barra dentro de la jornada (1 = primera barra del dia),
    # construido solo con informacion pasada/presente de la propia barra.
    bar_num = df.groupby(date_arr).cumcount().to_numpy() + 1

    # Lista de timestamps de cada dia, en orden cronologico, para poder
    # ubicar la barra numero "salida_barras" del dia siguiente con datos.
    date_to_ts = {d: sub.index.to_numpy() for d, sub in df.groupby(date_arr)}

    return daily_range, closes, anchor_ts_by_date, anchor_mask, bar_num, date_to_ts


def _daily_signal_table(daily_range, closes, atr_dias, racha_r, caida_atr):
    """Calcula, por dia de barra ancla, la racha exacta, la profundidad y
    la senal diaria, usando SOLO cierres y rangos de dias ya cerrados hasta
    D-1 para el ATR, y el propio cierre C(D) solo al momento en que esa
    barra ancla cierra (no antes)."""
    # ATR diario = media de rangos de los ultimos atr_dias dias YA CERRADOS
    # hasta D-1 inclusive: el shift(1) excluye el rango del propio dia D.
    atr_daily_all = daily_range.shift(1).rolling(atr_dias, min_periods=atr_dias).mean()
    atr_for_anchor = atr_daily_all.reindex(closes.index)

    r = int(racha_r)
    seq_ok = pd.Series(True, index=closes.index)
    for k in range(r):
        # C(D-k) < C(D-k-1) para k = 0..r-1  =>  C(D) < C(D-1) < ... < C(D-r)
        seq_ok = seq_ok & (closes.shift(k) < closes.shift(k + 1))

    # Limite de racha: C(D-r) > C(D-r-1), para que la senal sea puntual
    # (dispara una sola vez por episodio, no en cada dia de la racha).
    boundary_ok = closes.shift(r) > closes.shift(r + 1)

    # Profundidad: C(D-r) - C(D) >= caida_atr * ATR_diario
    depth = closes.shift(r) - closes
    depth_ok = depth >= (caida_atr * atr_for_anchor)

    valid = atr_for_anchor.notna()
    signal_daily = (seq_ok & boundary_ok & depth_ok & valid).fillna(False)

    table = pd.DataFrame(
        {
            "atr_daily": atr_for_anchor,
            "depth": depth,
            "seq_ok": seq_ok.astype(float),
            "boundary_ok": boundary_ok.astype(float),
            "signal_daily": signal_daily.astype(float),
        },
        index=closes.index,
    )
    return table, signal_daily


def indicators(df, racha_r, caida_atr, atr_dias, salida_barras):
    daily_range, closes, anchor_ts_by_date, anchor_mask, bar_num, _ = _build_daily_structures(df)
    table, _ = _daily_signal_table(daily_range, closes, atr_dias, racha_r, caida_atr)

    # Se traslada la tabla diaria (indexada por fecha) al timestamp EXACTO
    # de la barra ancla de cada dia, y luego se proyecta sobre todas las
    # barras intradia con un merge "backward": cada barra solo ve el ultimo
    # valor diario cuyo timestamp ancla es <= su propio timestamp. Asi, las
    # barras de un dia D ANTERIORES a las 22:45 siguen viendo el valor del
    # dia D-1 (el de D aun no existe), y la propia barra ancla de D es la
    # primera en ver el valor de D (que es, precisamente, su propio cierre).
    daily_table_ts = table.copy()
    daily_table_ts.index = pd.DatetimeIndex(anchor_ts_by_date.reindex(table.index).values)
    daily_table_ts = daily_table_ts[~daily_table_ts.index.isna()].sort_index()

    left = pd.DataFrame({"ts": df.index})
    right = daily_table_ts.reset_index().rename(columns={"index": "ts"})
    merged = pd.merge_asof(left, right, on="ts", direction="backward")
    merged.index = df.index

    out = pd.DataFrame(index=df.index)
    out["atr_daily"] = merged["atr_daily"]
    out["depth"] = merged["depth"]
    out["seq_ok"] = merged["seq_ok"]
    out["boundary_ok"] = merged["boundary_ok"]
    out["signal_daily"] = merged["signal_daily"]
    out["bar_num"] = bar_num
    out["anchor_flag"] = anchor_mask.astype(float)
    return out


def generate_signals(df, racha_r, caida_atr, atr_dias, salida_barras):
    daily_range, closes, anchor_ts_by_date, anchor_mask, bar_num, date_to_ts = _build_daily_structures(df)
    _, signal_daily = _daily_signal_table(daily_range, closes, atr_dias, racha_r, caida_atr)

    entry_dates = list(signal_daily.index[signal_daily.values])

    entries = pd.Series(False, index=df.index)
    for d in entry_dates:
        ts = anchor_ts_by_date.get(d)
        if ts is not None and not pd.isna(ts):
            entries.loc[ts] = True

    # Mapa "siguiente dia con datos", construido solo con el calendario de
    # fechas presentes (no con precios futuros): es informacion de
    # estructura temporal, no una senal basada en informacion de precio
    # posterior a la entrada.
    all_dates_sorted = sorted(date_to_ts.keys())
    next_date_map = {all_dates_sorted[i]: all_dates_sorted[i + 1] for i in range(len(all_dates_sorted) - 1)}

    sb = int(salida_barras)
    exits = pd.Series(False, index=df.index)
    for d in entry_dates:
        nd = next_date_map.get(d)
        if nd is None:
            continue
        ts_list = date_to_ts.get(nd)
        if ts_list is None or len(ts_list) == 0:
            continue
        idx = min(sb, len(ts_list)) - 1
        exits.loc[ts_list[idx]] = True

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)
    return entries, exits