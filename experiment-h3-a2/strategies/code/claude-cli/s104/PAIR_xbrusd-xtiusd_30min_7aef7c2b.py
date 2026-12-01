import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (10, 80, "int"),        # ventana para media/desv. del spread (z-score)
    "z_entry": (1.0, 3.0, "float"),  # umbral de entrada en unidades de z
    "z_exit": (0.1, 1.5, "float"),   # umbral de salida por reversión (|z| < z_exit)
    "vol_floor": (0.05, 0.75, "float"),  # percentil mínimo de volatilidad del residuo (0-1)
    "hold_max": (10, 200, "int"),    # barras máximas en posición sin reversión
}

_PCTL_WINDOW = 200  # ventana fija (barras) para el percentil de la desv. típica, según la idea


def indicators(df_a, df_b, z_win, z_entry, z_exit, vol_floor, hold_max):
    """
    Calcula el spread log(A)-log(B), su z-score con ventana z_win y el
    percentil histórico (últimas 200 barras) de la desviación típica que
    normaliza ese z-score. Todo con datos únicamente hasta la barra actual.
    """
    idx = df_a.index.intersection(df_b.index).sort_values()

    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)

    win = int(z_win)
    roll_mean = spread.rolling(window=win, min_periods=win).mean()
    roll_std = spread.rolling(window=win, min_periods=win).std(ddof=0)

    z = (spread - roll_mean) / roll_std.replace(0.0, np.nan)

    # Percentil de la propia desviación típica dentro de sus últimas _PCTL_WINDOW barras
    # (rank del valor actual respecto a la ventana que lo incluye: solo pasado+presente).
    min_p = min(50, _PCTL_WINDOW)
    std_percentile = roll_std.rolling(
        window=_PCTL_WINDOW, min_periods=min_p
    ).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)

    vol_ok = std_percentile > vol_floor

    out = pd.DataFrame(
        {
            "spread": spread,
            "roll_mean": roll_mean,
            "roll_std": roll_std,
            "z": z,
            "std_percentile": std_percentile,
            "vol_ok": vol_ok.astype(float),
            "z_entry_level": float(z_entry),
            "z_exit_level": float(z_exit),
            "hold_max_bars": float(hold_max),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, vol_floor, hold_max):
    """
    Largo del spread (comprar A / vender B) cuando el spread está barato
    (z < -z_entry) con volatilidad de residuo suficiente. Corto del spread
    (vender A / comprar B) cuando está caro (z > z_entry) bajo la misma
    condición. Se cierra por reversión (|z| < z_exit) o por tiempo máximo
    en posición (hold_max barras), lo que ocurra primero.
    """
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, vol_floor, hold_max)
    idx = ind.index

    z = ind["z"].to_numpy()
    vol_ok = ind["vol_ok"].to_numpy().astype(bool)

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    hold_max_int = int(hold_max)
    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue
        ok = bool(vol_ok[i])

        if position == 0:
            if ok and zi < -z_entry:
                position = 1
                bars_in_pos = 0
                entries_long[i] = True
            elif ok and zi > z_entry:
                position = -1
                bars_in_pos = 0
                entries_short[i] = True
        else:
            bars_in_pos += 1
            reverted = abs(zi) < z_exit
            timed_out = bars_in_pos >= hold_max_int
            if reverted or timed_out:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long_s = pd.Series(entries_long, index=idx).reindex(df_a.index, fill_value=False)
    exits_long_s = pd.Series(exits_long, index=idx).reindex(df_a.index, fill_value=False)
    entries_short_s = pd.Series(entries_short, index=idx).reindex(df_a.index, fill_value=False)
    exits_short_s = pd.Series(exits_short, index=idx).reindex(df_a.index, fill_value=False)

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s