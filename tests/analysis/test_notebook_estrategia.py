"""El cuaderno de estrategia se ejecuta de punta a punta.

Se siembra una estrategia sintética con la forma exacta que produce una sesión
real y se ejecuta el `.ipynb` completo. Un cuaderno que revienta en la celda 9
es inútil justo cuando hace falta, y con datos reales solo se descubre después
de una corrida de quince minutos.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from team_agent.persistence.db import init_db

RAIZ = Path(__file__).resolve().parents[2]

ESTRATEGIA_VALIDA = '''import pandas as pd

PARAM_SPACE = {
    "canal_entrada": (10, 60, "int"),
    "canal_salida": (5, 30, "int"),
}


def indicators(df, canal_entrada, canal_salida):
    alto = df["high"].rolling(canal_entrada).max()
    bajo = df["low"].rolling(canal_salida).min()
    return pd.DataFrame({"canal_alto": alto, "canal_bajo": bajo})


def generate_signals(df, canal_entrada, canal_salida):
    ind = indicators(df, canal_entrada, canal_salida)
    entradas = (df["close"] >= ind["canal_alto"].shift(1)).fillna(False)
    salidas = (df["close"] <= ind["canal_bajo"].shift(1)).fillna(False)
    return entradas, salidas
'''
NOTEBOOK = RAIZ / "notebooks" / "estrategia.ipynb"

pytest.importorskip("nbformat")


def _serie(n: int, semilla: int, deriva: float, desde: str) -> pd.Series:
    """Retornos horarios sintéticos a partir de una fecha.

    `desde` importa: el tramo de fuera de muestra va **después** del de dentro,
    con el hueco del embargo entre medias. Generarlos sobre el mismo periodo
    escondería los errores de eje del cuaderno.
    """
    rng = np.random.default_rng(semilla)
    idx = pd.date_range(desde, periods=n, freq="h")
    return pd.Series(rng.normal(deriva, 0.004, n), index=idx, name="return")


def _operaciones(n: int, semilla: int, desde: str) -> pd.DataFrame:
    """Con las mismas columnas que produce VectorBT.

    Las marcas de tiempo y los precios de entrada y salida no son adorno: el
    cuaderno dibuja cada operación como un segmento sobre el precio, y un
    fixture sin ellas dejaba de ejercitar ese gráfico.
    """
    rng = np.random.default_rng(semilla)
    entradas = pd.date_range(desde, periods=n, freq="12h")
    duracion = pd.to_timedelta(rng.integers(2, 40, n), unit="h")
    precio_e = 1800 + np.cumsum(rng.normal(0, 8, n))
    pnl = rng.normal(1.5, 20.0, n)
    return pd.DataFrame({
        "Entry Timestamp": entradas,
        "Exit Timestamp": entradas + duracion,
        "Avg Entry Price": precio_e,
        "Avg Exit Price": precio_e + pnl,
        "PnL": pnl,
        "Return": pnl / precio_e,
        "Size": np.ones(n),
        "Direction": "Long",
    })


@pytest.fixture(scope="module")
def experimento(tmp_path_factory) -> Path:
    """Un directorio de experimento con una estrategia sintética completa."""
    base = tmp_path_factory.mktemp("experimento")
    conn = init_db(base / "experiment.db")
    sid = "BREA_xauusd_1h_deadbeef"

    codigo = base / "strategies" / "code" / "kimi" / f"{sid}.py"
    codigo.parent.mkdir(parents=True, exist_ok=True)
    # Codigo compilable y ejecutable de verdad: el cuaderno lo compila para
    # dibujar las operaciones sobre el precio y para contrastar contra comprar
    # y mantener. Un cuerpo de relleno dejaba esas celdas sin ejercitar.
    codigo.write_text(ESTRATEGIA_VALIDA, encoding="utf-8")

    conn.execute(
        "INSERT INTO strategies VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (sid, "idea_1", "kimi", 1, "Ruptura de canal de Donchian", "xauusd", "1h",
         "ACTIVE", str(codigo.relative_to(base)), json.dumps({"canal_entrada": [10, 60]}),
         json.dumps({"canal_entrada": 31, "canal_salida": 15}), "2026-08-25T00:00:00Z",
         335, 349, "full", None, None, None, None, "sha_de_prueba_0123456789"),
    )
    conn.execute(
        "INSERT INTO ideas VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("idea_1", "kimi", 1, "2026-08-25", "Ruptura de canal", "ruptura",
         "self-generated", "llm", "breakout", "firma", 0, "APPROVED", None, sid,
         json.dumps({"instruments": ["xauusd"], "timeframe": "1h"})),
    )
    conn.execute(
        """INSERT INTO validation_reports VALUES
           (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,
            ?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        ("v1", sid, "2026-08-25T00:00:00Z", "[]", 1.28, 1.10, 0.91, 0.84, 0.42,
         4, 6, 0.81, 0.0012, 0.021, 1000, 4242, 0.73, 25, 0.51,
         0.52, 1.43, 1.61, 1.16, -0.15, -0.22,
         json.dumps({"xauusd": 1.0}), json.dumps({"long": 0.58, "short": 0.42}),
         "[]", "NEUTRAL", 1, 0,
         # Columnas del debate arbitrado (decisions/0095): esta estrategia
         # sintética se sembró en modo 'una_pasada', sin segunda ronda.
         "una_pasada", "NEUTRAL", None, None, None, None, None, None,
         None, None, None,
         # `ronda2_dictamino` (decisions/0096): None, no 0 — no hubo ronda 2
         # que dictaminara, que no es lo mismo que una que se intentó y falló.
         None,
         "sha_de_prueba_0123456789"),
    )

    for fase, n, semilla, deriva, inicio, fin in (
        ("insample", 3000, 1, 0.00012, "2018-01-01", "2022-03-03"),
        ("outsample", 2800, 2, 0.00009, "2022-03-10", "2026-05-01"),
    ):
        # Las series se generan sobre su periodo real, con el hueco del
        # embargo entre ambas.
        dir_bt = base / "backtests" / sid
        dir_bt.mkdir(parents=True, exist_ok=True)
        _serie(n, semilla, deriva, inicio).to_frame().to_parquet(
            dir_bt / f"{fase}_returns.parquet")
        _operaciones(340, semilla, inicio).to_parquet(dir_bt / f"{fase}_trades.parquet")
        conn.execute(
            "INSERT INTO backtest_results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (f"bt_{fase}", sid, fase, inicio, fin, json.dumps({"canal_entrada": 31}),
             1.31 if fase == "insample" else 1.28, 1.9, 0.8, -0.15, 0.42, 1.3,
             0.002, 340, 0.48,
             f"backtests/{sid}/{fase}_returns.parquet",
             f"backtests/{sid}/{fase}_trades.parquet", "sha_de_prueba_0123456789"),
        )
    conn.commit()
    conn.close()
    return base


def test_la_carga_recompone_la_estrategia(experimento):
    from team_agent.analysis.carga import cargar, listar

    e = cargar("BREA_xauusd_1h_deadbeef", experimento)
    assert e.aprobada and e.simbolo == "xauusd"
    assert e.params["canal_entrada"] == 31
    assert e.validacion["deflated_sharpe"] == pytest.approx(0.73)
    assert "generate_signals" in e.codigo

    # Cada tramo se rebasa a 1,0 por separado: encadenarlos daría a entender
    # que el capital de fuera hereda el de dentro, y son backtests distintos.
    assert e.dentro.equity.iloc[0] == pytest.approx(1 + e.dentro.retornos.iloc[0])
    assert e.fuera.equity.iloc[0] == pytest.approx(1 + e.fuera.retornos.iloc[0])
    assert (e.dentro.drawdown <= 1e-12).all(), "el drawdown nunca es positivo"

    assert len(listar(experimento)) == 1


def test_el_cuaderno_se_ejecuta_entero(experimento):
    """Ejecuta el `.ipynb` real contra el experimento sintético."""
    assert NOTEBOOK.exists(), "regenera con: python notebooks/_build_estrategia.py"
    entorno = {**os.environ,
               "TESIS_EXPERIMENT_DIR": str(experimento),
               "MPLBACKEND": "Agg"}
    proc = subprocess.run(
        [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
         "--execute", "--stdout",
         # Sin esto nbconvert elige el kernel "python3" del sistema, que no
         # tiene las dependencias del proyecto.
         "--ExecutePreprocessor.kernel_name=tesis", str(NOTEBOOK)],
        cwd=RAIZ, env=entorno, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, f"el cuaderno falló:\n{proc.stderr[-3000:]}"


def test_la_paleta_distingue_dentro_de_fuera(experimento):
    """La distinción dentro/fuera no puede depender de ver bien el color.

    Azul y naranja fueron validados a ΔE 24,7 bajo protanopía frente al piso
    de 8. Este test fija los valores para que un retoque de paleta no los
    degrade sin que salte nada.
    """
    from team_agent.analysis import estilo

    assert estilo.IS == "#2a78d6" and estilo.OOS == "#eb6834"
    assert estilo.IS != estilo.OOS
    # Los colores de estado nunca se solapan con los de serie.
    assert len({estilo.IS, estilo.OOS, estilo.BIEN, estilo.CRITICO}) == 4
