import numpy as np
import pandas as pd

# Nombre: Reversión del spread eurjpy-gbpjpy en 4h por z-score del log-cociente
# Instrumentos: df_a = eurjpy, df_b = gbpjpy | Timeframe: 4h

PARAM_SPACE = {
    "n_z": (10, 150, "int"),        # ventana para media/desviación del spread (barras de 4h)
    "z_in": (1.0, 3.0, "float"),    # umbral de entrada (|z| requerido para abrir spread)
    "z_out": (0.1, 1.5, "float"),   # umbral de salida por reversión a la media
    "z_stop": (2.5, 6.0, "float"),  # umbral de corte cuando el desajuste se amplía en vez de revertir
    "vol_mult": (1.2, 3.0, "float"),# múltiplo de la mediana de vol. del spread que bloquea nuevas entradas
}

# Máximo de barras en posición antes de forzar el cierre (10 días en 4h ~ ventana
# del flujo de carry/cobertura que motiva la tesis). Fijo: no es un parámetro
# libre porque el presupuesto de 5 parámetros ya está ocupado por n_z, z_in,
# z_out, z_stop y vol_mult, todos con impacto directo y distinto sobre las
# señales.
_HOLD_MAX_BARRAS = 60


def _construir_spread(df_a, df_b, n_z, vol_mult):
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    spread_mean = spread.rolling(n_z, min_periods=n_z).mean()
    spread_std = spread.rolling(n_z, min_periods=n_z).std()

    z = (spread - spread_mean) / spread_std

    vol_window = n_z * 3
    vol_mediana = spread_std.rolling(vol_window, min_periods=vol_window).median()
    vol_ratio = spread_std / vol_mediana

    vol_ok = (vol_ratio <= vol_mult).fillna(False)

    return idx, spread, spread_mean, spread_std, z, vol_ratio, vol_ok


def indicators(df_a, df_b, n_z, z_in, z_out, z_stop, vol_mult):
    idx, spread, spread_mean, spread_std, z, vol_ratio, vol_ok = _construir_spread(
        df_a, df_b, n_z, vol_mult
    )

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["vol_ratio"] = vol_ratio
    out["vol_ok"] = vol_ok
    # Umbrales de referencia (constantes por columna) para poder auditar
    # visualmente las bandas de entrada/salida/stop junto al z-score.
    out["z_in"] = z_in
    out["z_out"] = z_out
    out["z_stop"] = z_stop
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, z_stop, vol_mult):
    idx, spread, spread_mean, spread_std, z, vol_ratio, vol_ok = _construir_spread(
        df_a, df_b, n_z, vol_mult
    )

    n = len(idx)
    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    pos = 0  # 0 = plano, 1 = largo el spread (long a, short b), -1 = corto el spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if pos == 0:
            if vol_ok_vals[i]:
                if zi < -z_in:
                    pos = 1
                    bars_held = 0
                    entradas_largo[i] = True
                elif zi > z_in:
                    pos = -1
                    bars_held = 0
                    entradas_corto[i] = True
        elif pos == 1:
            bars_held += 1
            az = abs(zi)
            if az < z_out or az > z_stop or bars_held >= _HOLD_MAX_BARRAS:
                salidas_largo[i] = True
                pos = 0
                bars_held = 0
        else:  # pos == -1
            bars_held += 1
            az = abs(zi)
            if az < z_out or az > z_stop or bars_held >= _HOLD_MAX_BARRAS:
                salidas_corto[i] = True
                pos = 0
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto