# Equipos autónomos de agentes LLM para generar estrategias de trading cuantitativo

Código, datos y resultados de la tesis de Maestría en Ciencia de Datos (Universidad de Montevideo, 2026):

> **Evaluación de equipos autónomos de agentes LLM para la generación de estrategias de trading cuantitativo: organización, asignación de la búsqueda y validez estadística**
> Bruno Arezo da Rosa e Iván González. Tutor: César Reyes.

La tesis compara dos formas de organizar un equipo de agentes basados en modelos de lenguaje (Claude, de Anthropic) que proponen estrategias de trading, las convierten en código y las envían a un mismo laboratorio de validación:

- **Pipeline lineal** (línea de base): roles fijos en secuencia.
- **Mesa autónoma**: un líder reparte el presupuesto de búsqueda, dos escépticos evalúan las hipótesis y un forense diagnostica los fracasos.

Las hipótesis son cuatro: H1, mesa contra pipeline; H2, con y sin memoria compartida; H3, reemplazo del líder por un asignador de Thompson sampling, con los equipos A1 y A2; y H4, si lo aprobado es real, con una deflación a escala de fábrica y un test hacia adelante pre-registrado.

## Contenido

| Carpeta o archivo | Qué contiene |
|---|---|
| `team_agent/` | El pipeline lineal y el laboratorio de validación: motor de backtest, optimización, filtros, Deflated Sharpe Ratio, memoria, asignador de Thompson sampling, re-ejecución hacia adelante y verificación en MetaTrader 5. |
| `mesa/` | La mesa autónoma: agentes, servidor MCP con las herramientas del laboratorio y runner. |
| `analisis_tesis/` | Los scripts que generan las tablas y figuras de la tesis, con sus salidas (`salida_*`, `eda/`). |
| `preregistration/` | Los pre-registros de H3 y del test hacia adelante, con su hash SHA-256. |
| `data/` | Barras de 5 minutos de los 35 instrumentos: `broker/` (fuente principal, terminal MetaTrader 5) y `dukascopy/` (control de robustez en divisas). Se bajan con `descargar_datos.py`. |
| `experiment-claude/` | Resultados del pipeline lineal: 420 sesiones, con sus ideas, código generado, backtests y memoria. |
| `mesa/experiment-mesa/` | Resultados de la mesa autónoma: 36 sesiones, 30 limpias, con las transcripciones completas de los agentes. |
| `experiment-h3-a1/`, `experiment-h3-a2/` | Resultados de los equipos A1 y A2 de H3. Cada base parte de una copia del pipeline lineal hasta la sesión 420. |
| `experiment-ablation/` | Sesiones del pipeline lineal sin memoria (H2). |
| `mql5/` | Traducción a MQL5 de las estrategias aprobadas del pipeline lineal, para verificarlas en MetaTrader 5. |
| `tests/`, `mesa/tests/` | Pruebas automáticas (pytest). |

Cada directorio de resultados tiene una base SQLite (`experiment.db`) con las sesiones, las ideas, los backtests y los veredictos. En `strategies/` está el código que escribió el programador para cada idea, y en `backtests/` las series de retornos de cada estrategia.

## Instalación

Requiere Python 3.12.

```bash
git clone https://github.com/brunoarezo/llm-team-agent-research-trading-tesis.git
cd llm-team-agent-research-trading-tesis
python -m venv .venv && .venv/Scripts/activate   # en Linux o macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
python descargar_datos.py
```

## Datos y resultados

Los precios, las bases SQLite, las series de los backtests y las transcripciones no están en git: se publican como archivos .zip adjuntos a la [release v1.0](https://github.com/brunoarezo/llm-team-agent-research-trading-tesis/releases/tag/v1.0), sin límite de descargas. `descargar_datos.py` los baja, verifica su SHA-256 contra `datos_release.json` y los descomprime en las rutas que esperan los scripts. Se puede bajar solo una parte:

| Grupo | Contenido | Tamaño |
|---|---|---|
| `precios` | Barras de 5 minutos de los 35 instrumentos (`data/`) | 0,9 GB |
| `pipeline-lineal` | Base SQLite y series de los backtests del pipeline lineal (`experiment-claude/`), en dos partes | 2,3 GB |
| `mesa-h2-h3` | Mesa autónoma con sus transcripciones, H2, H3 y la re-ejecución hacia adelante de H4 | 0,5 GB |

```bash
python descargar_datos.py --lista              # grupos disponibles
python descargar_datos.py precios mesa-h2-h3   # solo esos grupos
```

Las pruebas se corren con `python -m pytest tests mesa/tests`.

## Reproducir las tablas y figuras de la tesis

Los scripts leen las bases y los datos incluidos, no llaman al modelo de lenguaje y se corren desde la raíz del repositorio:

| Script | Genera |
|---|---|
| `analisis_tesis/estilo.py` | Estilo común de todas las figuras: paleta (azul oscuro para la mesa, azul claro para el pipeline, naranja para los datos posteriores), letra y tamaño. |
| `analisis_tesis/fig_arquitectura.py` | Figuras 1 y 3 (arquitectura y reemplazo del líder). |
| `analisis_tesis/fig_datos.py` | Figuras 2 y 4 (diseño temporal y cobertura de los datos). |
| `analisis_tesis/eda.py` | Análisis exploratorio: Tablas 6 y 7 y Figuras 5 a 7. |
| `analisis_tesis/analisis_mesa.py` | H1: Tablas 8 y 10 y Figuras 8 y 9. |
| `analisis_tesis/analisis_mesa_celdas.py` | H1: descomposición por celda (Tabla 9) y estrategias independientes. Requiere correr antes `analisis_mesa.py`. |
| `analisis_tesis/analisis_h3.py` | H3: comparación A1 contra A2 y la escalera (Tabla 11), con 10 sesiones limpias por equipo. |
| `analisis_tesis/analisis_h3_20.py` | H3: extensión exploratoria a 20 sesiones por equipo. |
| `analisis_tesis/deflacion_fabrica.py` | H4: deflación a escala de fábrica (Tabla 12). |
| `analisis_tesis/hacia_adelante.py` | H4: re-ejecuta las estrategias con código y parámetros congelados sobre los datos posteriores. |
| `analisis_tesis/ventana_comun.py` | H4: contrastes en la ventana común (Tabla 13 y Figura 10); la ventana del pre-registro está en el Anexo 4 (Tabla 16). |

## Volver a correr los equipos

Correr sesiones nuevas requiere el CLI de Claude Code (el experimento usó la versión 2.1) con una cuenta propia. Los agentes no tienen acceso a internet: el pipeline llama al modelo sin herramientas y la mesa tiene bloqueadas la búsqueda y la lectura web.

- Pipeline lineal: `run_piloto_claude.py`, en cadena con `correr_fabrica.sh`; H2 sin memoria con `correr_ablation.sh`.
- Mesa autónoma: `python -m mesa.run_mesa`, en cadena con `mesa/correr_mesa.sh`.
- H3: `preparar_h3.py` copia el pipeline lineal para cada equipo y `correr_h3.py` alterna A1 y A2.
- MetaTrader 5 (solo Windows, con el terminal instalado): `verificar_mt5.py` y `verificar_mt5_par.py`.

## Notas para leer el código

- El código, las bases y los pre-registros usan los nombres internos del proyecto:

  | En el código | En la tesis |
  |---|---|
  | "control" o `claude-cli` | pipeline lineal |
  | `claude-mesa` | mesa autónoma |
  | "brazo" | equipo |
  | "ablación del líder" | reemplazo del líder |

  La numeración de tablas y figuras que citan algunos scripts corresponde a versiones anteriores del documento.
- Los comentarios citan con frecuencia `decisions/NNNN`. Es el registro interno de decisiones del proyecto, que no se publica con este repositorio.
- Los datos de precios se incluyen solo para reproducir la investigación. Son del bróker (descargados del terminal MetaTrader 5) y de Dukascopy, y su uso está sujeto a los términos de esos proveedores.
- Nada de este repositorio es una recomendación de inversión: la tesis concluye que no se encontró evidencia de que las estrategias aprobadas tengan una ventaja real.

## Licencia

Código bajo licencia MIT (ver `LICENSE`).
