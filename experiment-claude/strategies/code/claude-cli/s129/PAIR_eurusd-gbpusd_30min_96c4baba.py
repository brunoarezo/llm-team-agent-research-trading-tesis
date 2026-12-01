import numpy as np
import pandas as pd

PARAM_SPACE = {
    "beta_n": (20, 200, "int"),
    "spread_n": (5, 60, "int"),
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.0, 1.5, "float"),
}


def _bars_since(entry_bool):
    """Barras transcurridas desde la última señal True (0 en la propia barra
    de señal, NaN mientras no haya ocurrido ninguna). Solo mira hacia atrás:
    usa ffill, que propaga el último valor observado, nunca uno futuro."""
    idx = np.arange(len(entry_bool), dtype=float)
    marker = np.where(entry_bool.values, idx, np.nan)
    last_entry = pd.Series(marker, index=entry_bool.index).ffill()
    return pd.Series(idx, index=entry_bool.index) - last_entry


def indicators(df_a, df_b, beta_n, spread_n, z_n, z_entry, z_exit):
    # df_a = eurusd, df_b = gbpusd (orden dado en "Instrumentos: eurusd, gbpusd")
    close_a, close_b = df_a["close"].align(df_b["close"], join="inner")

    r_a = np.log(close_a / close_a.shift(1))
    r_b = np.log(close_b / close_b.shift(1))

    cov = r_b.rolling(beta_n).cov(r_a)
    var = r_a.rolling(beta_n).var()
    beta = (cov / var).replace([np.inf, -np.inf], np.nan)

    resid = r_b - beta * r_a
    spread_cum = resid.rolling(spread_n).sum()

    z_mean = spread_cum.rolling(z_n).mean()
    z_std = spread_cum.rolling(z_n).std().replace(0.0, np.nan)
    z = (spread_cum - z_mean) / z_std

    out = pd.DataFrame(index=close_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["beta"] = beta
    out["resid"] = resid
    out["spread_cum"] = spread_cum
    out["z_mean"] = z_mean
    out["z_std"] = z_std
    out["z"] = z
    out["z_entry_upper"] = z_entry
    out["z_entry_lower"] = -z_entry
    out["z_exit_thresh"] = z_exit
    return out


def generate_signals(df_a, df_b, beta_n, spread_n, z_n, z_entry, z_exit):
    ind = indicators(df_a, df_b, beta_n, spread_n, z_n, z_entry, z_exit)
    z = ind["z"]

    # "Largo" = comprar A(eurusd) y vender B(gbpusd).
    # Con resid = r_gbp - beta*r_eur:
    #   z >= +z_entry  -> spread CARO (gbp caro rel. a eur) -> vender gbpusd,
    #                      comprar eurusd  => LARGO del spread A/B.
    #   z <= -z_entry  -> spread BARATO (gbp barato rel. a eur) -> comprar
    #                      gbpusd, vender eurusd => CORTO del spread A/B.
    entradas_largo = (z >= z_entry).fillna(False)
    entradas_corto = (z <= -z_entry).fillna(False)

    hold_max = max(int(round(4 * spread_n)), 10)

    bars_since_long = _bars_since(entradas_largo)
    bars_since_corto = _bars_since(entradas_corto)

    reversion = (z.abs() <= z_exit).fillna(False)
    tiempo_agotado_largo = (bars_since_long >= hold_max).fillna(False)
    tiempo_agotado_corto = (bars_since_corto >= hold_max).fillna(False)

    salidas_largo = (reversion | tiempo_agotado_largo).fillna(False)
    salidas_corto = (reversion | tiempo_agotado_corto).fillna(False)

    # Exclusividad estricta entre las cuatro series (z_entry > 0 ya impide que
    # entradas_largo y entradas_corto coincidan, pero se refuerza igualmente).
    solapadas = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~solapadas
    entradas_corto = entradas_corto & ~solapadas

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto