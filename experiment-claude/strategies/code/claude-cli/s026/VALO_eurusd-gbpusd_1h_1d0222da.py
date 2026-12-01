import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k_bars": (2, 12, "int"),
    "vol_win": (100, 1000, "int"),
    "entry_z": (1.0, 3.5, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "max_bars": (12, 72, "int"),
}


def _core(df_a, df_b, k_bars, vol_win):
    """Cálculos comunes a indicators() y generate_signals(): spread log,
    desplazamiento rápido de k barras y su normalización por volatilidad
    reciente, más el filtro de sesión Londres-Nueva York."""
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)

    # Desplazamiento reciente del spread respecto de hace k_bars barras.
    displacement = spread - spread.shift(k_bars)

    # Volatilidad de ese mismo tipo de desplazamiento sobre una ventana larga
    # (solo usa historia pasada, min_periods evita arrancar con ventanas cortas).
    sigma_d = displacement.rolling(window=vol_win, min_periods=vol_win).std()

    z = displacement / sigma_d
    z = z.replace([np.inf, -np.inf], np.nan)

    # Ventana de solapamiento Londres-Nueva York, aprox. 12:00-20:00 UTC.
    hour = pd.Series(spread.index.hour, index=spread.index)
    in_session = (hour >= 12) & (hour < 20)

    return spread, displacement, sigma_d, z, in_session


def indicators(df_a, df_b, k_bars, vol_win, entry_z, exit_z, max_bars):
    spread, displacement, sigma_d, z, in_session = _core(df_a, df_b, k_bars, vol_win)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["displacement"] = displacement
    out["sigma_d"] = sigma_d
    out["z"] = z
    out["in_session"] = in_session.astype(bool)
    return out


def generate_signals(df_a, df_b, k_bars, vol_win, entry_z, exit_z, max_bars):
    spread, displacement, sigma_d, z, in_session = _core(df_a, df_b, k_bars, vol_win)

    idx = spread.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    session_vals = in_session.to_numpy()

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if session_vals[i]:
                if zi < -entry_z:
                    entries_long.iat[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > entry_z:
                    entries_short.iat[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                # Salida: la dislocación se revirtió (z volvió hacia/por encima
                # de -exit_z) o se agotó el horizonte máximo.
                if zi >= -exit_z or bars_in_pos >= max_bars:
                    exits_long.iat[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                if zi <= exit_z or bars_in_pos >= max_bars:
                    exits_short.iat[i] = True
                    position = 0
                    bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short