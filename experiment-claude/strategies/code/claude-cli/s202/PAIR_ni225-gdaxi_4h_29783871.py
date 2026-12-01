import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
    "vol_lookback": (100, 800, "int"),
}

# Percentil mínimo (sobre las últimas vol_lookback barras) que debe superar
# la desv. std. del ratio para habilitar una entrada. Fijo, no es parámetro
# libre porque por sí solo no mueve ninguna señal de forma independiente
# de vol_lookback (que sí es el parámetro que controla la ventana del filtro).
PERCENTIL_MIN_VOL = 0.40


def _rolling_percentile_actual(serie, ventana):
    # Percentil (0-1) que ocupa el valor de la barra actual dentro de la
    # ventana de las 'ventana' barras más recientes (incluida ella misma).
    # rolling() sólo mira hacia atrás -> no usa información futura.
    def _pct(x):
        actual = x[-1]
        return np.mean(x <= actual)

    return serie.rolling(window=ventana, min_periods=ventana).apply(_pct, raw=True)


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_lookback):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    ratio = close_a / close_b
    media_ratio = ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv_ratio = ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (ratio - media_ratio) / desv_ratio

    std_percentil = _rolling_percentile_actual(desv_ratio, vol_lookback)

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["media_ratio"] = media_ratio
    out["desv_ratio"] = desv_ratio
    out["z"] = z
    out["std_percentil"] = std_percentil
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_lookback):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_lookback)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = ind["z"].to_numpy()
    filtro_vals = ind["std_percentil"].to_numpy()

    position = 0  # 0 = plano, 1 = largo spread (largo A, corto B), -1 = corto spread
    bars_held = 0

    for i in range(len(idx)):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if np.isnan(zi) or np.isnan(fi):
            continue

        if position == 0:
            if fi >= PERCENTIL_MIN_VOL and zi < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_held = 0
            elif fi >= PERCENTIL_MIN_VOL and zi > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_held = 0
        else:
            bars_held += 1
            if position == 1:
                if abs(zi) < exit_z or bars_held >= hold_max:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_held = 0
            elif position == -1:
                if abs(zi) < exit_z or bars_held >= hold_max:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto