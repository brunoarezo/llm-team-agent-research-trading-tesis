import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_atr": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "barras_salida": (2, 48, "int"),
    "frac_reversion": (0.1, 0.5, "float"),
    "factor_stop": (1.5, 4.0, "float"),
}


def _align(df_a, df_b):
    common = df_a.index.intersection(df_b.index)
    return df_a.loc[common], df_b.loc[common], common


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def _atr(df, ventana_atr):
    tr = _true_range(df)
    return tr.rolling(ventana_atr, min_periods=ventana_atr).mean()


def _fixing_dislocation(df, ventana_atr, idx):
    # Ventana de fixing WMR 15:45-16:15 UTC, aproximada por hora/minuto de la barra
    # (timestamp = apertura de la barra, sin usar el módulo datetime).
    hour = idx.hour
    minute = idx.minute
    mask_start = pd.Series((hour == 15) & (minute == 45), index=idx)
    mask_end = pd.Series((hour == 16) & (minute == 15), index=idx)

    # La barra de cierre de ventana debe estar exactamente 2 barras (30 min)
    # despues de la barra de apertura de ventana: comprobacion causal (shift hacia atras).
    start_two_back = mask_start.shift(2).fillna(False).astype(bool)
    valid_window = mask_end & start_two_back

    atr = _atr(df, ventana_atr)
    first_open = df["open"].shift(2)
    price_change = df["close"] - first_open

    d_norm_raw = (price_change / atr).where(valid_window)
    # Valor disponible en la apertura de la barra posterior al cierre de la ventana.
    d_entry = d_norm_raw.shift(1)
    d_continuo = d_norm_raw.ffill()
    return d_entry, d_continuo, atr


def indicators(df_a, df_b, ventana_atr, umbral_entrada, barras_salida, frac_reversion, factor_stop):
    df_a, df_b, idx = _align(df_a, df_b)

    d1_entry, d1_continuo, atr_a = _fixing_dislocation(df_a, ventana_atr, idx)
    d2_entry, d2_continuo, atr_b = _fixing_dislocation(df_b, ventana_atr, idx)

    D_event = d1_entry - d2_entry
    D_continuo = d1_continuo - d2_continuo

    out = pd.DataFrame(index=idx)
    out["atr_a"] = atr_a
    out["atr_b"] = atr_b
    out["d1_norm"] = d1_continuo
    out["d2_norm"] = d2_continuo
    out["D"] = D_continuo
    out["D_event"] = D_event
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida_temprana"] = frac_reversion * umbral_entrada
    out["umbral_stop"] = factor_stop * umbral_entrada
    return out


def generate_signals(df_a, df_b, ventana_atr, umbral_entrada, barras_salida, frac_reversion, factor_stop):
    df_a, df_b, idx = _align(df_a, df_b)
    n = len(idx)

    d1_entry, _, atr_a = _fixing_dislocation(df_a, ventana_atr, idx)
    d2_entry, _, atr_b = _fixing_dislocation(df_b, ventana_atr, idx)
    D_event = (d1_entry - d2_entry).to_numpy()

    open_a = df_a["open"].to_numpy()
    open_b = df_b["open"].to_numpy()
    close_a = df_a["close"].to_numpy()
    close_b = df_b["close"].to_numpy()
    atr_a_vals = atr_a.to_numpy()
    atr_b_vals = atr_b.to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1
    a_entry_price = np.nan
    b_entry_price = np.nan
    atr_a_entry = np.nan
    atr_b_entry = np.nan

    for i in range(n):
        if position != 0:
            bars_held = i - entry_bar
            exit_now = False

            if not (np.isnan(atr_a_entry) or np.isnan(atr_b_entry)) and atr_a_entry > 0 and atr_b_entry > 0:
                d1_now = (close_a[i] - a_entry_price) / atr_a_entry
                d2_now = (close_b[i] - b_entry_price) / atr_b_entry
                D_now = d1_now - d2_now
            else:
                D_now = np.nan

            if bars_held >= barras_salida:
                exit_now = True
            elif not np.isnan(D_now) and abs(D_now) < frac_reversion * umbral_entrada:
                exit_now = True
            elif not np.isnan(D_now) and abs(D_now) > factor_stop * umbral_entrada:
                exit_now = True

            if exit_now:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0

        if position == 0:
            val = D_event[i]
            if not np.isnan(val) and not np.isnan(atr_a_vals[i]) and not np.isnan(atr_b_vals[i]):
                if val > umbral_entrada:
                    entries_short[i] = True
                    position = -1
                    entry_bar = i
                    a_entry_price = open_a[i]
                    b_entry_price = open_b[i]
                    atr_a_entry = atr_a_vals[i]
                    atr_b_entry = atr_b_vals[i]
                elif val < -umbral_entrada:
                    entries_long[i] = True
                    position = 1
                    entry_bar = i
                    a_entry_price = open_a[i]
                    b_entry_price = open_b[i]
                    atr_a_entry = atr_a_vals[i]
                    atr_b_entry = atr_b_vals[i]

    entradas_largo = pd.Series(entries_long, index=idx)
    salidas_largo = pd.Series(exits_long, index=idx)
    entradas_corto = pd.Series(entries_short, index=idx)
    salidas_corto = pd.Series(exits_short, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto