import numpy as np
import pandas as pd

# --- Constantes de sesión (no son parámetros libres: fijan la geometría horaria
# del fenómeno de liquidez, no un ajuste estadístico) ---
# Hora UTC aproximada del cierre de Nueva York / inicio de la ventana asiática ilíquida.
NYC_H = 21
# Hora UTC aproximada de la apertura de Londres / fin de la ventana ilíquida.
LON_H = 7

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),        # días usados para estimar sigma del residuo en la ventana
    "k_in": (0.5, 3.0, "float"),     # umbral de entrada, en múltiplos de sigma
    "k_out": (0.1, 0.9, "float"),    # fracción de reversión del desplazamiento para salir
    "stop_mult": (1.2, 4.0, "float"),# stop, en múltiplos de |d| en la entrada
    "hold_max": (4, 24, "int"),      # máximo de barras 1h en la posición
}


def _core(df_a, df_b, vol_n):
    """Calcula las series continuas comunes a indicators() y generate_signals().

    df_a = gbpusd, df_b = eurusd (orden del contrato de instrumentos).
    Todo se computa con información conocida hasta la barra actual: el ancla
    se propaga con ffill (solo hacia adelante desde el pasado) y sigma usa
    un rolling con shift(1) para excluir la observación del día en curso.
    """
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    s = np.log(close_a) - np.log(close_b)
    hour = pd.Series(idx.hour, index=idx)

    # Ancla: último valor de s observado en una barra de cierre de NY.
    # where() deja NaN fuera de esas barras; ffill() solo mira hacia atrás.
    anchor_points = s.where(hour == NYC_H)
    s_ancla = anchor_points.ffill()

    d = s - s_ancla

    is_london_open = hour == LON_H

    # Observaciones de d tomadas en el cierre de la ventana (apertura de Londres),
    # una por día hábil. Solo con estas se estima la volatilidad típica.
    d_at_lon = d.where(is_london_open).dropna()

    min_p = max(5, vol_n // 2)
    # shift(1): sigma del día t se calcula solo con los vol_n cierres de ventana
    # PREVIOS al día t, nunca con el propio d que se está evaluando.
    sigma_daily = d_at_lon.rolling(vol_n, min_periods=min_p).std().shift(1)

    sigma = sigma_daily.reindex(idx).ffill()

    return idx, s, s_ancla, d, sigma, hour, is_london_open


def indicators(df_a, df_b, vol_n, k_in, k_out, stop_mult, hold_max):
    idx, s, s_ancla, d, sigma, hour, is_london_open = _core(df_a, df_b, vol_n)

    z = d / sigma.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "s": s,
            "s_ancla": s_ancla,
            "d": d,
            "sigma": sigma,
            "d_over_sigma": z,
            "hour": hour,
            "is_london_open": is_london_open.astype(int),
            "umbral_entrada": k_in * sigma,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, vol_n, k_in, k_out, stop_mult, hold_max):
    idx, s, s_ancla, d, sigma, hour, is_london_open = _core(df_a, df_b, vol_n)

    n = len(idx)
    d_vals = d.to_numpy()
    sigma_vals = sigma.to_numpy()
    hour_vals = hour.to_numpy()
    lon_vals = is_london_open.to_numpy()

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0          # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_d = np.nan
    bars_in_pos = 0

    for i in range(n):
        h = hour_vals[i]
        di = d_vals[i]
        sig = sigma_vals[i]

        if position == 0:
            # Solo se evalúa la entrada en la primera barra de la apertura de Londres.
            if lon_vals[i] and not np.isnan(di) and not np.isnan(sig) and sig > 0:
                if di < -k_in * sig:
                    entries_long[i] = True
                    position = 1
                    entry_d = di
                    bars_in_pos = 0
                elif di > k_in * sig:
                    entries_short[i] = True
                    position = -1
                    entry_d = di
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = False

            if not np.isnan(di) and not np.isnan(entry_d) and entry_d != 0.0:
                ratio = abs(di) / abs(entry_d)
                if ratio < k_out:
                    exit_now = True          # (1) reversión suficiente del residuo
                if ratio > stop_mult:
                    exit_now = True          # (3) no revierte: reprecio persistente

            if bars_in_pos >= hold_max:
                exit_now = True              # (2) hold máximo alcanzado

            if h == NYC_H:
                # No cruzar de nuevo hacia la ventana ilíquida: forzar cierre
                # al llegar al siguiente cierre de Nueva York.
                exit_now = True

            if exit_now:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                entry_d = np.nan
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx, name="entries_long")
    exits_long = pd.Series(exits_long, index=idx, name="exits_long")
    entries_short = pd.Series(entries_short, index=idx, name="entries_short")
    exits_short = pd.Series(exits_short, index=idx, name="exits_short")

    return entries_long, exits_long, entries_short, exits_short