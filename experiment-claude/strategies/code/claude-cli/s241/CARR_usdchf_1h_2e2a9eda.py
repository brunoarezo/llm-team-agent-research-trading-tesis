import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 22, "int"),
    "mult_rango": (0.5, 2.5, "float"),
    "hold_bars": (3, 48, "int"),
    "sl_atr": (0.5, 4.0, "float"),
    "atr_period": (10, 30, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_entrada, mult_rango, hold_bars, sl_atr, atr_period):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Rango verdadero de la barra previa (ya cerrada respecto a la barra actual)
    tr_prev = tr.shift(1)
    atr_prev = atr.shift(1)

    dia_semana = df.index.dayofweek.to_series(index=df.index)
    hora = df.index.hour.to_series(index=df.index)

    ratio_rango = tr_prev / atr_prev

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["tr_prev"] = tr_prev
    out["atr_prev"] = atr_prev
    out["ratio_rango_prev_atr"] = ratio_rango
    out["dia_semana"] = dia_semana
    out["hora"] = hora
    return out


def generate_signals(df, hora_entrada, mult_rango, hold_bars, sl_atr, atr_period):
    ind = indicators(df, hora_entrada, mult_rango, hold_bars, sl_atr, atr_period)

    es_miercoles = ind["dia_semana"] == 2
    es_hora_entrada = ind["hora"] == hora_entrada
    rango_no_extremo = ind["ratio_rango_prev_atr"] < mult_rango
    datos_validos = ind["atr_prev"].notna() & ind["tr_prev"].notna()

    entries = es_miercoles & es_hora_entrada & rango_no_extremo & datos_validos
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        entry_price = close[i]
        atr_at_entry = atr_vals[i]
        if not np.isfinite(atr_at_entry) or atr_at_entry <= 0:
            atr_at_entry = 0.0

        exit_pos = min(i + hold_bars, n - 1)
        # Recorre barras posteriores a la entrada buscando el stop de pérdida acumulada
        for j in range(i + 1, min(i + hold_bars, n - 1) + 1):
            perdida = entry_price - close[j]
            if atr_at_entry > 0 and perdida > sl_atr * atr_at_entry:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits