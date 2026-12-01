import numpy as np
import pandas as pd

# Filtro fijo de volatilidad mínima relativa a la mediana móvil de 500 barras.
# No es un parámetro libre: solo evita operar cuando el residuo está anormalmente comprimido.
_VOL_MIN_RATIO = 0.5
_VOL_MEDIAN_WINDOW = 500

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "hold_bars": (5, 100, "int"),
    "z_stop": (2.5, 6.0, "float"),
}


def _compute_core(df_a, df_b, ventana):
    """Log-spread, media/desviación móviles y z-score, todo causal (ventanas cerradas)."""
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].reindex(df_a.index).astype(float)

    log_spread = np.log(close_a) - np.log(close_b)

    roll_mean = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    roll_std = log_spread.rolling(window=ventana, min_periods=ventana).std(ddof=1)

    std_safe = roll_std.replace(0.0, np.nan)
    zscore = (log_spread - roll_mean) / std_safe

    vol_median = roll_std.rolling(
        window=_VOL_MEDIAN_WINDOW, min_periods=ventana
    ).median()
    vol_threshold = _VOL_MIN_RATIO * vol_median
    vol_ok = (roll_std > vol_threshold).fillna(False)

    return log_spread, roll_mean, roll_std, zscore, vol_threshold, vol_ok


def indicators(df_a, df_b, ventana, z_in, z_out, hold_bars, z_stop):
    log_spread, roll_mean, roll_std, zscore, vol_threshold, vol_ok = _compute_core(
        df_a, df_b, ventana
    )

    out = pd.DataFrame(index=df_a.index)
    out["log_spread"] = log_spread
    out["roll_mean"] = roll_mean
    out["roll_std"] = roll_std
    out["zscore"] = zscore
    out["vol_threshold"] = vol_threshold
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, hold_bars, z_stop):
    _, _, _, zscore, _, vol_ok = _compute_core(df_a, df_b, ventana)

    n = len(df_a.index)

    # Copias explícitas y contiguas: evita heredar arrays de solo lectura
    # (p. ej. por copy-on-write de pandas) al indexar/mutar en el bucle.
    z_vals = np.array(zscore.to_numpy(), dtype=float, copy=True)
    vol_ok_vals = np.array(vol_ok.to_numpy(), dtype=bool, copy=True)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    # Asegura z_out < z_in y z_stop > z_in aunque el muestreo del grid los solape.
    z_out_eff = min(float(z_out), float(z_in) - 1e-6)
    z_out_eff = max(z_out_eff, 0.0)
    z_stop_eff = max(float(z_stop), float(z_in) + 1e-6)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if vol_ok_vals[i]:
                if zi <= -z_in:
                    entries_long[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi >= z_in:
                    entries_short[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            if position == 1:
                reverted = zi >= -z_out_eff
                broke_down = zi <= -z_stop_eff
                timed_out = bars_in_pos >= hold_bars
                if reverted or broke_down or timed_out:
                    exits_long[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                reverted = zi <= z_out_eff
                broke_down = zi >= z_stop_eff
                timed_out = bars_in_pos >= hold_bars
                if reverted or broke_down or timed_out:
                    exits_short[i] = True
                    position = 0
                    bars_in_pos = 0

    idx = df_a.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )