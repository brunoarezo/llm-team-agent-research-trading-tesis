import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini_asia": (0, 4, "int"),
    "hora_fin_asia": (5, 9, "int"),
    "k_break": (0.0, 0.25, "float"),
    "n_barras_ventana": (4, 24, "int"),
    "hold_bars": (4, 30, "int"),
}


def indicators(df, hora_ini_asia, hora_fin_asia, k_break, n_barras_ventana, hold_bars):
    idx = df.index
    hour_vals = idx.hour + idx.minute / 60.0
    hour = pd.Series(hour_vals, index=idx)
    date_key = idx.normalize()

    asia_mask = (hour >= hora_ini_asia) & (hour < hora_fin_asia)

    masked_high = df['high'].where(asia_mask)
    masked_low = df['low'].where(asia_mask)

    # Máximo/mínimo del rango asiático calculado de forma causal: dentro de
    # cada día se acumula (cummax/cummin) solo con las barras ya cerradas de
    # la ventana asiática, y luego se propaga hacia adelante (ffill) dentro
    # del mismo día para que el valor quede "congelado" tras el cierre de la
    # ventana. Nunca usa barras futuras.
    asia_high = masked_high.groupby(date_key).cummax()
    asia_high = asia_high.groupby(date_key).ffill()

    asia_low = masked_low.groupby(date_key).cummin()
    asia_low = asia_low.groupby(date_key).ffill()

    asia_range = asia_high - asia_low
    breakout_level = asia_high + k_break * asia_range

    post_asia = (hour >= hora_fin_asia).astype(int)
    bars_since_open = post_asia.groupby(date_key).cumsum()

    out = pd.DataFrame(index=df.index)
    out['hour'] = hour
    out['asia_high'] = asia_high
    out['asia_low'] = asia_low
    out['asia_range'] = asia_range
    out['breakout_level'] = breakout_level
    out['bars_since_open'] = bars_since_open
    return out


def generate_signals(df, hora_ini_asia, hora_fin_asia, k_break, n_barras_ventana, hold_bars):
    ind = indicators(df, hora_ini_asia, hora_fin_asia, k_break, n_barras_ventana, hold_bars)
    date_key = df.index.normalize()

    entry_window = (ind['bars_since_open'] >= 1) & (ind['bars_since_open'] <= n_barras_ventana)
    breakout_cond = (df['close'] > ind['breakout_level']) & (ind['asia_range'] > 0)

    raw_entry = (entry_window & breakout_cond & ind['breakout_level'].notna()).astype(int)

    # Solo se admite la PRIMERA barra del día que cumple la condición de
    # ruptura dentro de la ventana de Londres.
    first_per_day = raw_entry.groupby(date_key).cumsum()
    entradas = (raw_entry.astype(bool)) & (first_per_day == 1)

    n = len(df)
    bar_pos = pd.Series(np.arange(n, dtype=float), index=df.index)
    last_entry_pos = bar_pos.where(entradas).ffill()
    bars_since_entry = bar_pos - last_entry_pos

    exit_hold = bars_since_entry >= hold_bars
    exit_invalid = df['close'] < ind['asia_high']

    salidas = (exit_hold | exit_invalid) & last_entry_pos.notna()

    entradas = entradas.fillna(False).astype(bool)
    salidas = salidas.fillna(False).astype(bool)

    return entradas, salidas