"""
board_scanner.py
Extrae FEN de un screenshot de tablero de ajedrez.
Sin API externa. Funciona con cualquier estilo visual de chess.com/lichess.

Algoritmo:
  1. Detectar y recortar el tablero (OpenCV contornos + warp perspectiva)
  2. Eliminar márgenes de coordenadas (_refine_board_crop por varianza)
  3. Para cada casilla 64×64:
     a. Detectar si hay pieza (análisis de color vs fondo)
     b. Determinar color de la pieza (blanco = píxeles brillantes, negro = píxeles oscuros)
     c. Clasificar el TIPO de pieza por silueta binaria (template matching de formas)
  4. Construir FEN y validar con python-chess

La silueta binaria es invariante al estilo visual: funciona para piezas neo,
classic, cburnett, wikipedia, etc. porque las FORMAS de las piezas son
prácticamente idénticas entre sets.
"""

import io
import os
import logging
import requests

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

PIECE_CODES = ['wK', 'wQ', 'wR', 'wB', 'wN', 'wP',
               'bK', 'bQ', 'bR', 'bB', 'bN', 'bP']

# Plantillas de Wikipedia — solo necesitamos la FORMA (canal alfa)
TEMPLATE_URL = 'https://chessboardjs.com/img/chesspieces/wikipedia/{piece}.png'

BOARD_SIZE   = 512
SQUARE_SIZE  = BOARD_SIZE // 8  # 64 px

# Directorio de caché para las plantillas descargadas
TEMPLATES_DIR = os.path.join(
    os.path.dirname(__file__), '..', 'static', 'chess_templates'
)

# Caché en memoria: piece_code → silueta binaria 64×64 uint8 (0 o 255)
_silhouette_cache: dict[str, np.ndarray] | None = None


# ---------------------------------------------------------------------------
# Descarga y preparación de siluetas (canal alfa de cada PNG)
# ---------------------------------------------------------------------------

def _ensure_templates() -> None:
    os.makedirs(TEMPLATES_DIR, exist_ok=True)
    for piece in PIECE_CODES:
        path = os.path.join(TEMPLATES_DIR, f'{piece}.png')
        if not os.path.exists(path):
            url = TEMPLATE_URL.format(piece=piece)
            logger.info('Descargando template %s', piece)
            r = requests.get(url, timeout=15)
            r.raise_for_status()
            with open(path, 'wb') as f:
                f.write(r.content)


def _load_silhouettes() -> dict[str, np.ndarray]:
    """
    Carga los canales alfa de los PNGs de piezas como siluetas binarias.
    Crea dos siluetas por tipo de pieza (blanca/negra tienen la misma forma).

    Devuelve: piece_code → silueta binaria 64×64 uint8 (0 o 255)
    """
    global _silhouette_cache
    if _silhouette_cache is not None:
        return _silhouette_cache

    _ensure_templates()
    cache: dict[str, np.ndarray] = {}

    # Los tipos de piezas comparten silueta: wK y bK tienen la misma forma
    for piece in PIECE_CODES:
        path = os.path.join(TEMPLATES_DIR, f'{piece}.png')
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            logger.warning('No se pudo cargar template %s', piece)
            continue

        if img.shape[2] == 4:
            alpha = img[:, :, 3]
        else:
            # Sin canal alfa: convertir a gris y umbralizar
            gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, alpha = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

        # Redimensionar a SQUARE_SIZE y binarizar
        alpha_resized = cv2.resize(alpha, (SQUARE_SIZE, SQUARE_SIZE))
        _, binary = cv2.threshold(alpha_resized, 64, 255, cv2.THRESH_BINARY)
        cache[piece] = binary

    _silhouette_cache = cache
    return cache


# ---------------------------------------------------------------------------
# Detección del tablero
# ---------------------------------------------------------------------------

def _cluster_positions(positions: list[int], gap: int = 15) -> list[int]:
    """Agrupa posiciones cercanas y retorna el centroide de cada grupo."""
    if not positions:
        return []
    positions = sorted(set(positions))
    groups: list[list[int]] = [[positions[0]]]
    for p in positions[1:]:
        if p - groups[-1][-1] <= gap:
            groups[-1].append(p)
        else:
            groups.append([p])
    return [int(np.mean(g)) for g in groups]


def _find_chess_grid_lines(positions: list[int],
                           img_size: int) -> list[int] | None:
    """
    Dado un conjunto de líneas detectadas (posiciones en píxeles),
    encuentra el subconjunto de 9 líneas que forman una cuadrícula 8×8
    aproximadamente uniforme (el tablero de ajedrez).

    Retorna las 9 posiciones ordenadas o None si no se puede encontrar.
    """
    n = len(positions)
    if n < 9:
        return None

    # Intentar todas las combinaciones de 9 líneas (limitado si hay muchas)
    from itertools import combinations
    best_lines = None
    best_score = float('inf')

    candidates = positions if n <= 15 else positions
    for combo in combinations(range(n), 9):
        pts = [positions[i] for i in combo]
        pts_sorted = sorted(pts)
        spacings = [pts_sorted[i+1] - pts_sorted[i] for i in range(8)]
        if min(spacings) < 20:      # casillas demasiado pequeñas
            continue
        mean_sp = float(np.mean(spacings))
        std_sp  = float(np.std(spacings))
        score   = std_sp / max(mean_sp, 1)   # coef. de variación (0 = uniforme)
        if score < best_score:
            best_score = score
            best_lines = pts_sorted

    # Aceptar si la variación relativa es < 15%
    return best_lines if (best_score < 0.15 and best_lines is not None) else None


def _detect_grid_lines(img_bgr: np.ndarray) -> tuple[list[int], list[int]] | None:
    """
    Detecta las 9 líneas horizontales y 9 verticales del tablero de ajedrez
    en la imagen original (sin warp previo).

    Retorna (row_lines, col_lines) o None si no se puede detectar.
    row_lines: 9 posiciones Y ordenadas (límites de fila del tablero)
    col_lines: 9 posiciones X ordenadas (límites de columna del tablero)
    """
    h_img, w_img = img_bgr.shape[:2]
    gray   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges  = cv2.Canny(gray, 50, 150)
    min_line = int(min(h_img, w_img) * 0.12)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                            threshold=80,
                            minLineLength=min_line,
                            maxLineGap=10)
    if lines is None:
        return None

    h_lines_y: list[int] = []
    v_lines_x: list[int] = []
    for l in lines:
        x1, y1, x2, y2 = l[0]
        if abs(y2 - y1) < 5:
            h_lines_y.append(min(y1, y2))
        elif abs(x2 - x1) < 5:
            v_lines_x.append(min(x1, x2))

    h_clustered = _cluster_positions(h_lines_y)
    v_clustered = _cluster_positions(v_lines_x)

    row_lines = _find_chess_grid_lines(h_clustered, h_img)
    col_lines = _find_chess_grid_lines(v_clustered, w_img)

    if row_lines is None or col_lines is None:
        return None

    return row_lines, col_lines


def _extract_tiles_from_grid(img_bgr: np.ndarray,
                              row_lines: list[int],
                              col_lines: list[int]
                              ) -> list[list[np.ndarray]] | None:
    """
    Extrae las 64 casillas del tablero usando las posiciones exactas de la
    cuadrícula. Cada casilla se redimensiona a SQUARE_SIZE×SQUARE_SIZE.

    Este método es preciso porque usa los límites REALES de cada casilla
    (no asume casillas de 64px uniformes).
    """
    h_img, w_img = img_bgr.shape[:2]
    tiles: list[list[np.ndarray]] = []

    for r in range(8):
        row_tiles: list[np.ndarray] = []
        y0 = max(0, row_lines[r])
        y1 = min(h_img, row_lines[r + 1])
        for c in range(8):
            x0 = max(0, col_lines[c])
            x1 = min(w_img, col_lines[c + 1])
            if y1 <= y0 or x1 <= x0:
                return None
            tile = img_bgr[y0:y1, x0:x1]
            tile = cv2.resize(tile, (SQUARE_SIZE, SQUARE_SIZE),
                              interpolation=cv2.INTER_LINEAR)
            row_tiles.append(tile)
        tiles.append(row_tiles)

    logger.debug('Tiles extraídos desde grid con %d×%d celdas', 8, 8)
    return tiles


def _find_board_hough(img_bgr: np.ndarray) -> np.ndarray | None:
    """
    Detecta el tablero de ajedrez usando líneas de Hough y retorna un
    crop cuadrado redimensionado a BOARD_SIZE×BOARD_SIZE.
    Usado para validación y como referencia visual.
    """
    result = _detect_grid_lines(img_bgr)
    if result is None:
        return None

    row_lines, col_lines = result
    h_img, w_img = img_bgr.shape[:2]
    y0 = max(0, row_lines[0])
    x0 = max(0, col_lines[0])
    y1_ = min(h_img, row_lines[-1])
    x1_ = min(w_img, col_lines[-1])

    crop = img_bgr[y0:y1_, x0:x1_]
    if crop.size == 0:
        return None

    logger.debug('Tablero Hough: (%d,%d)-(%d,%d)', x0, y0, x1_, y1_)
    return cv2.resize(crop, (BOARD_SIZE, BOARD_SIZE))


def _find_board_contours(img_bgr: np.ndarray) -> np.ndarray | None:
    """
    Método de respaldo: busca el mayor contorno rectangular.
    """
    gray     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges    = cv2.Canny(gray, 30, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    h, w = img_bgr.shape[:2]
    min_area = (min(h, w) * 0.25) ** 2

    for cnt in contours[:20]:
        if cv2.contourArea(cnt) < min_area:
            break
        peri   = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) == 4:
            pts = _order_points(approx.reshape(4, 2).astype(np.float32))
            dst = np.array([[0, 0], [BOARD_SIZE - 1, 0],
                            [BOARD_SIZE - 1, BOARD_SIZE - 1], [0, BOARD_SIZE - 1]],
                           dtype=np.float32)
            M      = cv2.getPerspectiveTransform(pts, dst)
            warped = cv2.warpPerspective(img_bgr, M, (BOARD_SIZE, BOARD_SIZE))
            if _looks_like_board(warped):
                return warped

    return None


def _find_board(img_bgr: np.ndarray) -> np.ndarray | None:
    """
    Intenta detectar el tablero primero con Hough (preciso para screenshots)
    y, si falla, con contornos + perspectiva (útil para fotos físicas).
    """
    result = _find_board_hough(img_bgr)
    if result is not None and _looks_like_board(result):
        return result

    result = _find_board_contours(img_bgr)
    if result is not None:
        return result

    # Último recurso: recorte central cuadrado
    return _crop_central_square(img_bgr)


def _order_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _looks_like_board(img: np.ndarray) -> bool:
    sq = BOARD_SIZE // 8
    means = [img[r*sq:(r+1)*sq, c*sq:(c+1)*sq].mean()
             for r in range(8) for c in range(8)]
    return float(np.array(means).std()) > 20.0


def _tiles_look_like_board(tiles: list[list[np.ndarray]]) -> bool:
    """
    Verifica que los tiles extraídos muestren el patrón alternado claro/oscuro
    de un tablero de ajedrez.

    Criterio: las casillas (r+c)%2==0 y (r+c)%2==1 deben tener
    distribuciones de brillo significativamente distintas (diferencia > 25).
    También exige que la desviación estándar global de los brillos > 15.
    """
    gray_means: list[float] = []
    light_vals: list[float] = []
    dark_vals:  list[float] = []

    for r in range(8):
        for c in range(8):
            tile = tiles[r][c]
            mean_gray = float(cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY).mean())
            gray_means.append(mean_gray)
            if (r + c) % 2 == 0:
                light_vals.append(mean_gray)
            else:
                dark_vals.append(mean_gray)

    # Global variation must exist
    if float(np.std(gray_means)) < 15.0:
        return False

    # Light and dark groups must be distinct
    diff = abs(float(np.mean(light_vals)) - float(np.mean(dark_vals)))
    return diff > 20.0


def _crop_central_square(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    side = min(h, w)
    crop = img_bgr[(h-side)//2:(h-side)//2+side,
                   (w-side)//2:(w-side)//2+side]
    return cv2.resize(crop, (BOARD_SIZE, BOARD_SIZE))


# ---------------------------------------------------------------------------
# Clasificación de piezas (dos pasos: color → tipo por silueta)
# ---------------------------------------------------------------------------

def _get_bg_color(sq: np.ndarray) -> np.ndarray:
    """
    Estima el color de fondo de la casilla tomando la mediana de las esquinas.
    Las esquinas de una casilla de ajedrez digital son siempre fondo puro.
    """
    m = max(3, SQUARE_SIZE // 16)   # margen de esquina (3-4 px)
    corners = np.vstack([
        sq[:m, :m].reshape(-1, 3),
        sq[:m, -m:].reshape(-1, 3),
        sq[-m:, :m].reshape(-1, 3),
        sq[-m:, -m:].reshape(-1, 3),
    ])
    return np.median(corners, axis=0)


def _get_fg_mask(sq: np.ndarray, bg: np.ndarray,
                 diff_thresh: float = 22.0) -> np.ndarray:
    """
    Crea una máscara de píxeles de pieza (foreground).
    Devuelve una máscara booleana True donde hay pieza.
    """
    diff = np.sqrt(np.sum((sq.astype(float) - bg) ** 2, axis=2))
    return diff > diff_thresh


def _piece_color(sq: np.ndarray, fg_mask: np.ndarray,
                 bg: np.ndarray | None = None) -> str | None:
    """
    Determina si la pieza es blanca o negra usando la MEDIANA (p50)
    del brillo de los píxeles de foreground.

    Por qué la mediana es robusta frente a p85:
    - Las piezas blancas (chess.com/lichess) tienen ~80% cuerpo brillante
      (crema/marfil, 130-220) y ~20% contorno oscuro → mediana ALTA (>100)
    - Las piezas negras tienen ~80% cuerpo oscuro (0-80) y ~20% contorno
      brillante (200-255) para visibilidad → mediana MUY BAJA (<90)
    - p85 falla porque el contorno brillante de piezas negras empuja p85 a
      172-221, solapando con piezas blancas. La mediana no se ve afectada.

    Filtro acromático: las casillas con highlights (rojo/amarillo/verde)
    generan píxeles de anti-aliasing cromáticos en los bordes de la pieza
    que distorsionan el brillo mediano. Los píxeles del cuerpo de la pieza
    son casi grises (canal B ≈ G ≈ R, croma < 50). Filtrar los cromáticos
    evita la clasificación errónea de rey negro sobre casilla roja como blanco.

    Thresholds calibrados empíricamente en chess.com cburnett + wikipedia:
    - p50 > 100 → blanca  (rango observado: 112-215)
    - p50 <  90 → negra   (rango observado:   0- 89)
    - 90-100    → zona ambigua → fallback por comparación relativa vs fondo
    """
    gray_tile = cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY)
    gray_all  = gray_tile[fg_mask]
    if gray_all.size == 0:
        return None

    # Filtrar píxeles cromáticos (anti-aliasing de highlights de color).
    # Los píxeles del cuerpo de la pieza son casi grises. Umbral de croma = 80:
    #  - Anti-aliasing pieza-sobre-casilla-marrón (Aimchess): croma ≤ 79 → MANTENER
    #  - Anti-aliasing pieza-sobre-casilla-roja/amarilla (highlight): croma ≥ 100 → FILTRAR
    # Umbral de 80 distingue el anti-aliasing del tablero (≤79) del de los highlights (≥100)
    # sin afectar a los píxeles del cuerpo de la pieza (croma ≈ 0-20).
    fg_pixels = sq[fg_mask].astype(int)   # shape (N, 3) en BGR
    chroma    = fg_pixels.max(axis=1) - fg_pixels.min(axis=1)
    achro_mask = chroma < 80

    # Usar solo píxeles acromáticos si hay suficientes (≥10% del fg o mínimo 5 px).
    min_achro = max(5, int(0.10 * gray_all.size))
    gray_vals = gray_all[achro_mask] if achro_mask.sum() >= min_achro else gray_all

    p50 = float(np.median(gray_vals))

    if p50 > 100:
        return 'w'
    elif p50 < 90:
        return 'b'

    # Zona ambigua (90-100): comparación relativa vs brillo del fondo
    if bg is not None:
        bg_gray = float(np.mean(cv2.cvtColor(
            np.array([[bg]], dtype=np.uint8), cv2.COLOR_BGR2GRAY
        )))
        mean_br = float(gray_vals.mean())
        if mean_br > bg_gray + 5:
            return 'w'
        elif mean_br < bg_gray - 5:
            return 'b'

    return None   # realmente ambiguo → descartar


def _match_piece_type(sq_binary: np.ndarray,
                      silhouettes: dict[str, np.ndarray],
                      color: str) -> tuple[str, float]:
    """
    Clasifica el TIPO de pieza comparando su silueta binaria contra los 6 tipos.
    Solo compara los templates del color correcto.

    La silueta binaria es invariante al estilo visual: todas las piezas
    "rey" tienen la misma silueta independientemente del set de piezas.
    """
    piece_types = ['K', 'Q', 'R', 'B', 'N', 'P']
    best_score  = -1.0
    best_type   = 'P'  # default: peón (pieza más común)

    for pt in piece_types:
        code     = f'{color}{pt}'
        if code not in silhouettes:
            continue
        tmpl_sil = silhouettes[code].astype(np.float32)
        sq_sil   = sq_binary.astype(np.float32)

        # TM_CCOEFF_NORMED sobre imágenes binarias → compara la FORMA
        result = cv2.matchTemplate(sq_sil, tmpl_sil, cv2.TM_CCOEFF_NORMED)
        score  = float(result.max())
        if score > best_score:
            best_score = score
            best_type  = pt

    return f'{color}{best_type}', best_score


def _classify_square(sq: np.ndarray,
                     silhouettes: dict[str, np.ndarray],
                     min_fg_ratio: float = 0.08,
                     min_score:    float = 0.05,
                     ) -> tuple[str | None, float]:
    """
    Clasifica una casilla en tres pasos:
      1. ¿Hay pieza? (ratio de píxeles de pieza)
      2. ¿De qué color? (brillo de los píxeles de pieza)
      3. ¿Qué tipo? (silueta binaria)

    Umbral fg subido a 0.08 (era 0.05) para reducir falsos positivos
    por anti-aliasing en los bordes del tablero.
    Si fg_ratio > 0.75 la estimación de bg probablemente falló (casilla
    de borde con coordenadas): se reestima el fondo con la mediana global.
    """
    bg       = _get_bg_color(sq)
    fg_mask  = _get_fg_mask(sq, bg)
    fg_ratio = float(fg_mask.mean())

    # Si casi todo el tile es "foreground", el estimador de bg falló.
    # Reestimar con la mediana de todos los píxeles del tile.
    if fg_ratio > 0.75:
        bg_robust = np.median(sq.reshape(-1, 3), axis=0)
        fg_mask   = _get_fg_mask(sq, bg_robust)
        fg_ratio  = float(fg_mask.mean())
        bg        = bg_robust   # usar bg robusto para color también

    if fg_ratio < min_fg_ratio:
        return None, 0.0   # casilla vacía (o falso positivo de borde)

    # Verificar que el fondo tiene un color de casilla de ajedrez válido.
    # Las casillas de ajedrez oscilan entre ~130 (oscuras) y ~220 (claras).
    # Si bg_gray > 235, es probablemente el margen o etiqueta de coordenadas.
    bg_uint8 = np.array([[bg]], dtype=np.uint8)
    bg_gray_val = float(np.mean(cv2.cvtColor(bg_uint8, cv2.COLOR_BGR2GRAY)))
    if bg_gray_val > 235 or bg_gray_val < 40:
        return None, 0.0   # no es una casilla de ajedrez real

    color = _piece_color(sq, fg_mask, bg=bg)
    if color is None:
        return None, 0.0   # casilla ambigua

    # Crear silueta binaria de la casilla para comparación de forma
    sq_binary = (fg_mask * 255).astype(np.uint8)

    piece_code, score = _match_piece_type(sq_binary, silhouettes, color)

    # Rechazar clasificaciones con score muy bajo (pieza dudosa)
    if score < min_score:
        return None, 0.0

    return piece_code, score


# ---------------------------------------------------------------------------
# Validación con reglas de ajedrez
# ---------------------------------------------------------------------------

def _find_violations(grid: list[list[str | None]],
                     scores: list[list[float]]) -> list[tuple[int, int, str]]:
    violations: list[tuple[float, int, int, str]] = []

    for col in range(8):
        if grid[0][col] == 'bP':
            violations.append((scores[0][col], 0, col, 'peon_negro_fila8'))
        if grid[7][col] == 'wP':
            violations.append((scores[7][col], 7, col, 'peon_blanco_fila1'))

    wk = [(r, c) for r in range(8) for c in range(8) if grid[r][c] == 'wK']
    bk = [(r, c) for r in range(8) for c in range(8) if grid[r][c] == 'bK']

    if len(wk) > 1:
        wk_s = sorted([(scores[r][c], r, c) for r, c in wk], reverse=True)
        for _, r, c in wk_s[1:]:
            violations.append((scores[r][c], r, c, 'rey_blanco_dup'))
    if len(bk) > 1:
        bk_s = sorted([(scores[r][c], r, c) for r, c in bk], reverse=True)
        for _, r, c in bk_s[1:]:
            violations.append((scores[r][c], r, c, 'rey_negro_dup'))

    for color, sym in (('w', 'wP'), ('b', 'bP')):
        lst = sorted([(scores[r][c], r, c) for r in range(8) for c in range(8)
                      if grid[r][c] == sym])
        if len(lst) > 8:
            for sc, r, c in lst[:len(lst)-8]:
                violations.append((sc, r, c, 'exceso_peones'))

    for color in ('w', 'b'):
        lst = sorted([(scores[r][c], r, c) for r in range(8) for c in range(8)
                      if grid[r][c] and grid[r][c][0] == color])
        if len(lst) > 16:
            for sc, r, c in lst[:len(lst)-16]:
                violations.append((sc, r, c, 'exceso_piezas'))

    violations.sort(key=lambda x: x[0])
    return [(r, c, reason) for _, r, c, reason in violations]


def _match_piece_type_no_king(sq_binary: np.ndarray,
                               silhouettes: dict[str, np.ndarray],
                               color: str) -> tuple[str, float]:
    """Como _match_piece_type pero excluyendo el Rey (evita ciclos en validación)."""
    piece_types = ['Q', 'R', 'B', 'N', 'P']   # sin 'K'
    best_score  = -1.0
    best_type   = 'P'
    for pt in piece_types:
        code = f'{color}{pt}'
        if code not in silhouettes:
            continue
        result = cv2.matchTemplate(sq_binary.astype(np.float32),
                                   silhouettes[code].astype(np.float32),
                                   cv2.TM_CCOEFF_NORMED)
        score = float(result.max())
        if score > best_score:
            best_score = score
            best_type  = pt
    return f'{color}{best_type}', best_score


def _validate_grid(grid, scores, sq_imgs, silhouettes):
    """
    Corrige violaciones de reglas, máximo 2 pasadas.

    Para reyes duplicados: fuerza el color contrario y, si el resultado
    sigue siendo un rey (el contorno de flecha de movimiento se parece a
    un rey), prueba los tipos de pieza sin rey. Si ninguno supera el umbral
    mínimo (0.05), marca la casilla como vacía.
    """
    for _ in range(2):
        violations = _find_violations(grid, scores)
        if not violations:
            break
        for row, col, reason in violations:
            sq = sq_imgs[row][col]
            grid[row][col]   = None
            scores[row][col] = 0.0

            # Para reyes duplicados: forzar el color contrario al detectado
            # (si hay 2 reyes blancos, uno debe ser el rey negro y viceversa)
            if reason in ('rey_blanco_dup', 'rey_negro_dup'):
                forced_color = 'b' if reason == 'rey_blanco_dup' else 'w'
                bg      = _get_bg_color(sq)
                fg_mask = _get_fg_mask(sq, bg, diff_thresh=15.0)
                if fg_mask.mean() > 0.05:
                    sq_bin = (fg_mask * 255).astype(np.uint8)
                    code, sc = _match_piece_type(sq_bin, silhouettes, forced_color)

                    # Si sigue siendo un rey (ciclo de clasificación), probar
                    # tipos sin rey. Si el mejor score es < 0.05, vaciar casilla.
                    if code and code[1] == 'K':
                        code2, sc2 = _match_piece_type_no_king(
                            sq_bin, silhouettes, forced_color
                        )
                        if sc2 >= 0.05:
                            code, sc = code2, sc2
                        else:
                            code, sc = None, 0.0   # artefacto (flecha, etc.)

                    grid[row][col]   = code
                    scores[row][col] = sc
                continue

            # Para otras violaciones: re-clasificar con umbral más bajo
            bg      = _get_bg_color(sq)
            fg_mask = _get_fg_mask(sq, bg, diff_thresh=15.0)
            if fg_mask.mean() > 0.03:
                color = _piece_color(sq, fg_mask, bg=bg)
                if color:
                    sq_bin = (fg_mask * 255).astype(np.uint8)
                    code, sc = _match_piece_type(sq_bin, silhouettes, color)
                    grid[row][col]   = code
                    scores[row][col] = sc
    return grid


# ---------------------------------------------------------------------------
# Construcción del FEN
# ---------------------------------------------------------------------------

PIECE_TO_FEN = {
    'wK': 'K', 'wQ': 'Q', 'wR': 'R', 'wB': 'B', 'wN': 'N', 'wP': 'P',
    'bK': 'k', 'bQ': 'q', 'bR': 'r', 'bB': 'b', 'bN': 'n', 'bP': 'p',
}


def _grid_to_fen(grid: list[list[str | None]]) -> str:
    rows = []
    for rank in grid:
        row_str, empty = '', 0
        for piece in rank:
            if piece is None:
                empty += 1
            else:
                if empty:
                    row_str += str(empty)
                    empty = 0
                row_str += PIECE_TO_FEN[piece]
        if empty:
            row_str += str(empty)
        rows.append(row_str)
    return '/'.join(rows)


def _detect_orientation(grid: list[list[str | None]]) -> bool:
    """True = tablero desde el lado de blancas (más piezas blancas abajo)."""
    wb = sum(1 for c in range(8) for r in (6, 7)
             if grid[r][c] and grid[r][c][0] == 'w')
    wt = sum(1 for c in range(8) for r in (0, 1)
             if grid[r][c] and grid[r][c][0] == 'w')
    return wb >= wt


# ---------------------------------------------------------------------------
# Pipeline completo: tiles → FEN + status de chess
# ---------------------------------------------------------------------------

def _tiles_to_fen_status(
    sq_imgs_raw: list[list[np.ndarray]],
    silhouettes: dict[str, np.ndarray],
) -> tuple[str, str, int, list[list[str | None]]]:
    """
    Ejecuta la pipeline completa desde tiles crudos hasta FEN + validación:
      1. Clasificar 64 casillas
      2. Detectar orientación y corregir si es perspectiva de negras
      3. Validar con reglas de ajedrez
      4. Construir FEN y comprobar con python-chess

    Devuelve (fen, turno, status_code, grid_final).
    status_code: 0 = posición válida; bits según python-chess Board.STATUS_*.
    """
    grid:    list[list[str | None]] = []
    scores:  list[list[float]]      = []
    sq_imgs: list[list[np.ndarray]] = []

    for row in range(8):
        rank, row_sc, row_imgs = [], [], []
        for col in range(8):
            tile = sq_imgs_raw[row][col]
            piece, score = _classify_square(tile, silhouettes)
            rank.append(piece)
            row_sc.append(score)
            row_imgs.append(tile)
        grid.append(rank)
        scores.append(row_sc)
        sq_imgs.append(row_imgs)

    # Corrección de orientación (tablero visto desde lado de negras)
    if not _detect_orientation(grid):
        grid    = [list(reversed(r)) for r in reversed(grid)]
        scores  = [list(reversed(r)) for r in reversed(scores)]
        sq_imgs = [list(reversed(r)) for r in reversed(sq_imgs)]

    # Validación con reglas de ajedrez
    grid = _validate_grid(grid, scores, sq_imgs, silhouettes)

    fen = _grid_to_fen(grid)

    # Verificación con python-chess + detección automática de turno
    turno  = 'w'
    status = 9999
    try:
        import chess as _chess
        b_w     = _chess.Board(fen + ' w - - 0 1')
        status  = int(b_w.status())
        if status & 0x400:          # OPPOSITE_CHECK → probar turno negro
            b_b      = _chess.Board(fen + ' b - - 0 1')
            status_b = int(b_b.status())
            if status_b < status:
                turno  = 'b'
                status = status_b
    except Exception:
        pass

    return fen, turno, status, grid


# ---------------------------------------------------------------------------
# Punto de entrada público
# ---------------------------------------------------------------------------

def screenshot_to_fen(img_bytes: bytes) -> dict:
    """
    Convierte una imagen PNG/JPG/WEBP de un tablero de ajedrez a FEN.

    Usa análisis de color + silueta binaria para clasificar piezas.
    Funciona para cualquier estilo visual de chess.com, lichess, etc.

    Retorna:
        {'fen': '<notación FEN de piezas>', 'turno': 'w', 'error': None}
        {'fen': None, 'turno': None, 'error': '<mensaje de error>'}
    """
    try:
        silhouettes = _load_silhouettes()
        if not silhouettes:
            return {'fen': None, 'turno': None,
                    'error': 'No se pudieron cargar los templates de siluetas'}

        # Decodificar imagen
        pil_img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        # 1. Intentar detección precisa de la cuadrícula (Hough)
        sq_imgs_raw: list[list[np.ndarray]] | None = None
        grid_result: tuple[list[int], list[int]] | None = None

        hough_result = _detect_grid_lines(img_bgr)
        if hough_result is not None:
            row_lines, col_lines = hough_result
            tiles_candidate = _extract_tiles_from_grid(img_bgr, row_lines, col_lines)
            # Verificar que los tiles muestran el patrón alternado de un tablero
            if tiles_candidate is not None and _tiles_look_like_board(tiles_candidate):
                sq_imgs_raw = tiles_candidate
                grid_result = hough_result
            else:
                logger.debug('Grid Hough detectado pero no parece tablero de ajedrez')

        # 2. Fallback: detectar tablero como región rectangular y dividir 8×8
        if sq_imgs_raw is None:
            board = _find_board(img_bgr)
            if board is None:
                return {'fen': None, 'turno': None,
                        'error': 'No se encontró el tablero en la imagen'}
            sq = SQUARE_SIZE
            sq_imgs_raw = [
                [board[r*sq:(r+1)*sq, c*sq:(c+1)*sq] for c in range(8)]
                for r in range(8)
            ]

        # Pipeline principal: clasificar → orientar → validar → FEN
        fen, turno, status_final, _ = _tiles_to_fen_status(sq_imgs_raw, silhouettes)
        logger.info('FEN extraído: %s', fen)

        # ----------------------------------------------------------------
        # Corrección de grid Hough desplazado en una fila.
        #
        # Causa: en algunas capturas (Aimchess, tablero desde perspectiva
        # de negras) el detector Hough incluye la franja de borde superior
        # del tablero como fila 0 y NO detecta la línea inferior de la fila
        # 8 real. Consecuencia: el scanner lee filas [borde, rank1..rank7]
        # en lugar de [rank1..rank8], produciendo peones en la última fila
        # del FEN (STATUS_PAWNS_ON_BACKRANK bit 32).
        #
        # Fix: si se detecta PAWNS_ON_BACKRANK Y el grid vino de Hough,
        # intentar un grid ajustado: descartar la primera línea detectada
        # y extrapolar una nueva línea al final (una casilla más abajo).
        # Si el nuevo FEN tiene menor status, usarlo.
        # ----------------------------------------------------------------
        STATUS_PAWNS_ON_BACKRANK = 32
        if (status_final & STATUS_PAWNS_ON_BACKRANK) and grid_result is not None:
            row_lines_orig, col_lines_orig = grid_result
            spacing   = row_lines_orig[-1] - row_lines_orig[-2]
            new_bottom = min(row_lines_orig[-1] + spacing, img_bgr.shape[0])
            adjusted_rows = list(row_lines_orig[1:]) + [new_bottom]

            tiles_adj = _extract_tiles_from_grid(img_bgr, adjusted_rows, col_lines_orig)
            if tiles_adj is not None and _tiles_look_like_board(tiles_adj):
                fen2, turno2, status2, _ = _tiles_to_fen_status(tiles_adj, silhouettes)
                if status2 < status_final:
                    logger.debug(
                        'Grid ajustado mejora status %d → %d', status_final, status2
                    )
                    fen, turno, status_final = fen2, turno2, status2

        if status_final:
            logger.warning('FEN con irregularidades (status=%s): %s', status_final, fen)

        return {'fen': fen, 'turno': turno, 'error': None}

    except Exception as exc:
        logger.error('Error en board_scanner: %s', exc, exc_info=True)
        return {'fen': None, 'turno': None, 'error': f'Error al procesar imagen: {exc}'}
