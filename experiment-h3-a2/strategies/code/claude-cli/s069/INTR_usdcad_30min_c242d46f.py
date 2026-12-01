import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (11, 14, "int"),
    "k_barras": (2, 6, "int"),
    "factor_rango": (0.5, 2.5, "float"),
    "atr_period": (10, 30, "int"),
    "hold_bars": (1, 6, "int"),
}


def _session_info(df, hora_inicio, k_barras):
    hour = df.index.hour
    minute = df.index.minute
    minutos_dia = hour * 60 + minute
    inicio_min = hora_inicio * 60
    fin_min = inicio_min + k_barras * 30

    en_ventana = (minutos_dia >= inicio_min) & (minutos_dia < fin_min)
    es_primera_barra = minutos_dia == inicio_min
    es_ultima_barra = minutos_dia == (fin_min - 30)

    return pd.Series(en_ventana, index=df.index), pd.Series(es_primera_barra, index=df.index), pd.Series(es_ultima_barra, index=df.index)


def indicators(df, hora_inicio, k_barras, factor_rango, atr_period, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    rango_barra = high - low
    cuerpo_alcista = close - open_

    en_ventana, es_primera_barra, es_ultima_barra = _session_info(df, hora_inicio, k_barras)

    umbral_rango = atr * factor_rango

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rango_barra"] = rango_barra
    out["umbral_rango"] = umbral_rango
    out["cuerpo_alcista"] = cuerpo_alcista
    out["en_ventana"] = en_ventana.astype(float)
    out["es_primera_barra"] = es_primera_barra.astype(float)
    out["es_ultima_barra"] = es_ultima_barra.astype(float)
    out["hold_bars_val"] = float(hold_bars)

    return out


def generate_signals(df, hora_inicio, k_barras, factor_rango, atr_period, hold_bars):
    ind = indicators(df, hora_inicio, k_barras, factor_rango, atr_period, hold_bars)

    es_primera_barra = ind["es_primera_barra"].astype(bool)
    es_ultima_barra = ind["es_ultima_barra"].astype(bool)

    barra_valida = (
        (ind["cuerpo_alcista"] > 0)
        & (ind["rango_barra"] > ind["umbral_rango"])
        & ind["atr"].notna()
    )

    senal_en_primera_barra = es_primera_barra & barra_valida

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    idx_ultima = np.where(es_ultima_barra.values)[0]

    signal_positions = np.where(senal_en_primera_barra.values)[0]

    for pos in signal_positions:
        entry_pos = pos + 1
        if entry_pos >= n:
            continue
        entries.iloc[entry_pos] = True

        exit_by_hold = entry_pos + hold_bars
        if exit_by_hold >= n:
            exit_by_hold = n - 1

        posteriores_ultima = idx_ultima[idx_ultima >= entry_pos]
        if len(posteriores_ultima) > 0:
            exit_by_window = posteriores_ultima[0]
        else:
            exit_by_window = n - 1

        exit_pos = min(exit_by_hold, exit_by_window)
        exits.iloc[exit_pos] = True

    return entries, exits