import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Reversion de sobreventa forzada en AUD/USD 1h con filtro de hora de
# liquidez asiatica.
#
# Tesis: una caida de retorno horario muy por encima de la volatilidad
# reciente, ocurrida durante la sesion asiatica/pre-Londres (libro fino,
# ordenes de cobertura de riesgo mueven el precio mas alla de su impacto
# justo), tiende a revertir cuando Londres abre y repone liquidez. Se evita
# comprar dentro de una devaluacion estructural exigiendo que el precio no
# este muy por debajo de su media de tendencia de largo plazo.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "vol_win":   (10, 60, "int"),     # ventana (barras 1h) para la sigma de retornos recientes
    "k_sigma":   (1.0, 3.5, "float"), # umbral de caida anormal, en multiplos de sigma
    "trend_n":   (20, 200, "int"),    # ventana larga para la media de tendencia
    "hold_bars": (3, 24, "int"),      # barras de permanencia maxima tras la entrada
    "tp_sigma":  (0.5, 3.0, "float"), # objetivo de recuperacion, en multiplos de sigma
}

# Constantes con razon economica fija, no sujetas a optimizacion:
_H_INI = 21       # hora GMT de inicio de la ventana asiatica/pre-Londres
_H_FIN = 6        # hora GMT de fin de la ventana (exclusiva)
_TREND_TOL = 0.5  # tolerancia por debajo de la media de tendencia, en sigmas diarias
_SL_SIGMA = 2.0   # stop de salida, en multiplos de sigma horaria


def indicators(df, vol_win, k_sigma, trend_n, hold_bars, tp_sigma):
    """Valores continuos intermedios (nada de senales booleanas aqui)."""
    close = df["close"]

    # Retorno logaritmico de la barra cerrada (solo usa close[t] y close[t-1])
    r = np.log(close / close.shift(1))

    # Volatilidad reciente de retornos 1h
    sigma = r.rolling(vol_win, min_periods=vol_win).std()

    # Media de tendencia de largo plazo
    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    # Proxy de volatilidad diaria a partir de la volatilidad horaria (24 barras/dia)
    daily_vol = sigma * math.sqrt(24.0)

    # Desviacion del precio respecto a la tendencia, normalizada en sigmas diarias
    denom = (trend_ma * daily_vol).replace(0.0, np.nan)
    trend_dev = (close - trend_ma) / denom

    # Caida normalizada por volatilidad: cuantas sigmas cayo esta barra
    drop_z = r / sigma.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["sigma"] = sigma
    out["trend_ma"] = trend_ma
    out["daily_vol"] = daily_vol
    out["trend_dev"] = trend_dev
    out["drop_z"] = drop_z
    return out


def generate_signals(df, vol_win, k_sigma, trend_n, hold_bars, tp_sigma):
    ind = indicators(df, vol_win, k_sigma, trend_n, hold_bars, tp_sigma)

    r = ind["r"]
    sigma = ind["sigma"]
    trend_ma = ind["trend_ma"]
    trend_dev = ind["trend_dev"]
    close = df["close"]

    # Ventana horaria asiatica/pre-Londres, envolviendo la medianoche GMT
    hour = df.index.hour
    if _H_INI > _H_FIN:
        in_window_arr = (hour >= _H_INI) | (hour < _H_FIN)
    else:
        in_window_arr = (hour >= _H_INI) & (hour < _H_FIN)
    in_window = pd.Series(in_window_arr, index=df.index)

    # No comprar dentro de una devaluacion estructural: el precio debe estar
    # por encima de la tendencia, o a lo sumo trend_tol sigmas diarias por debajo
    trend_ok = (close > trend_ma) | (trend_dev >= -_TREND_TOL)

    valid = r.notna() & sigma.notna() & trend_ma.notna() & trend_dev.notna()

    # Condicion unica del fenomeno: caida desproporcionada para el regimen actual
    raw_entry = (r < -k_sigma * sigma) & in_window & trend_ok & valid

    n = len(df)
    close_v = close.values
    sigma_v = sigma.values
    raw_v = raw_entry.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_sigma = np.nan

    for t in range(n):
        if in_position:
            bars_held = t - entry_idx
            has_sigma = not np.isnan(entry_sigma)
            tp_hit = has_sigma and (close_v[t] >= entry_price + tp_sigma * entry_sigma)
            sl_hit = has_sigma and (close_v[t] <= entry_price - _SL_SIGMA * entry_sigma)
            time_hit = bars_held >= hold_bars

            if tp_hit or sl_hit or time_hit:
                exits[t] = True
                in_position = False
        else:
            if raw_v[t]:
                entries[t] = True
                in_position = True
                entry_idx = t
                entry_price = close_v[t]
                entry_sigma = sigma_v[t]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s