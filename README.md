# ♟️ tablero-claro

**Herramientas locales de análisis de ajedrez — sin APIs externas, sin nube, sin cuentas.**
*Local chess analysis tools — no external APIs, no cloud, no accounts. English summary below.*

---

## Qué hay aquí

### 📷 `board_scanner.py` — screenshot → FEN
Extrae la posición (FEN) de una **captura de pantalla de cualquier tablero** de
chess.com o lichess, usando solo OpenCV — la imagen nunca sale de tu máquina.

- Detecta y recorta el tablero (contornos + corrección de perspectiva)
- Clasifica cada pieza por **silueta binaria**, invariante al estilo visual
  (funciona con sets neo, classic, cburnett, wikipedia…)
- Valida el resultado con `python-chess`

```bash
python3 board_scanner.py captura.png
# → rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -
```

### 📊 `analizar_partida.py` — informe cuantitativo de una partida
Analiza un PGN con **Stockfish** y genera un informe HTML (y PDF opcional en
macOS) con: precisión por jugada, errores/imprecisiones clasificados, curva de
evaluación, momentos críticos con la línea mejor en notación española.

```bash
python3 analizar_partida.py partida.pgn --yo tu_alias
# --yo orienta el tablero desde tu bando (o edita MIS_ALIAS en el fichero)
```

## Instalación

```bash
pip3 install -r requirements.txt
brew install stockfish        # (o el gestor de paquetes de tu sistema)
```

## Filosofía

Todo corre **en local**. Ninguna imagen, partida ni dato viaja a ningún
servidor. Nació como parte de un sistema personal de entrenamiento y se
publica por si a alguien más le sirve.

**Se ofrece tal cual** (as-is), sin promesa de soporte ni mantenimiento —
aunque los issues con buena letra siempre se leen con cariño.

---

## English summary

Local chess tooling, zero cloud: **`board_scanner.py`** turns a screenshot of
any chess.com/lichess board into a FEN string using pure OpenCV (binary-
silhouette piece classification, robust across visual piece sets).
**`analizar_partida.py`** produces a quantitative Stockfish report (HTML/PDF)
for a PGN game: per-move accuracy, blunder classification, eval curve,
critical moments. Everything runs on your machine; nothing is uploaded.
Provided as-is.

---

*Creado en coautoría: Ramón Herrera ⨯ Claude (Anthropic). 2026.*
