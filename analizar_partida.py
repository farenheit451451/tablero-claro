#!/usr/bin/env python3
"""
analizar_partida.py — Informe cuantitativo automático de una partida de ajedrez.

Recibe un PGN (vale el export de chess.com/lichess con anotaciones y relojes),
lo analiza con Stockfish y genera en data/analisis/ un informe HTML imprimible
y su PDF: gráfico de evaluación, estadísticas, momentos críticos con tablero y
variantes del motor. La narrativa de entrenador no la pone este script: eso se
lo pides a Claude con el informe delante.

Uso:
    python3 analizar_partida.py partida.pgn
    python3 analizar_partida.py partida.pgn --escritorio      # copia el PDF al Escritorio
    python3 analizar_partida.py partida.pgn --depth 22 --sin-pdf

Dependencias: python-chess (pip3), stockfish (brew). Para el PDF, swiftc
(Command Line Tools de Xcode); si falta, se genera solo el HTML.
"""
import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime

import chess
import chess.engine
import chess.pgn
import chess.svg

BASE = os.path.dirname(os.path.abspath(__file__))
SALIDA_DEFECTO = os.path.join(BASE, 'data', 'analisis')
CACHE = os.path.join(SALIDA_DEFECTO, '.cache')

# Alias del jugador en las plataformas (los tableros se orientan desde su bando).
# Configúralos aquí o pásalos con --yo <alias> en cada ejecución.
MIS_ALIAS = set()

# ---------------------------------------------------------------- utilidades

def san_es(san):
    """SAN inglés -> letras españolas (K/Q/R/B/N -> R/D/T/A/C)."""
    return san.translate(str.maketrans('KQRBN', 'RDTAC'))

def linea_es(board, pv, max_moves=8):
    b = board.copy()
    partes = []
    for mv in pv[:max_moves]:
        num = f"{b.fullmove_number}." if b.turn == chess.WHITE else (f"{b.fullmove_number}..." if not partes else "")
        partes.append(f"{num}{san_es(b.san(mv))}")
        b.push(mv)
    return ' '.join(partes)

def cp_blancas(info):
    # score(mate_score=...) maneja bien los signos, incluido el mate ya dado
    # (MateGiven), que a mano salia con el signo invertido e inflaba el ACPL.
    return info['score'].white().score(mate_score=10000)

def fmt_eval(cp):
    if abs(cp) >= 9000:
        n = (10000 - abs(cp)) // 10
        return f"#{n}" if cp > 0 else f"#-{n}"
    return f"{cp/100:+.2f}"

def slug(texto):
    texto = re.sub(r'[^\w\-]+', '_', texto, flags=re.UNICODE).strip('_')
    return texto or 'partida'

# ---------------------------------------------------------------- análisis

def analizar(game, engine, depth):
    board = game.board()
    filas = []
    for node in game.mainline():
        move = node.move
        mejor = engine.analyse(board, chess.engine.Limit(depth=depth))
        mejor_cp = cp_blancas(mejor)
        mejor_san = san_es(board.san(mejor['pv'][0])) if mejor.get('pv') else '—'
        fila = {
            'num': board.fullmove_number,
            'blancas': board.turn == chess.WHITE,
            'san': san_es(board.san(move)),
            'fen_antes': board.fen(),
            'mejor': mejor_san,
        }
        board.push(move)
        despues = engine.analyse(board, chess.engine.Limit(depth=depth))
        cp = cp_blancas(despues)
        fila['eval'] = cp
        fila['perdida'] = (mejor_cp - cp) if fila['blancas'] else (cp - mejor_cp)
        filas.append(fila)
        etiqueta = f"{fila['num']}.{'' if fila['blancas'] else '..'}{fila['san']}"
        print(f"  {etiqueta:12s} eval={fmt_eval(cp):>7s} perdida={fila['perdida']:+5d}cp", flush=True)
    return filas

def momentos_criticos(filas, maximo=6, umbral=250):
    graves = sorted((f for f in filas if f['perdida'] >= umbral),
                    key=lambda f: f['perdida'], reverse=True)[:maximo]
    return sorted(graves, key=lambda f: (f['num'], not f['blancas']))

def profundizar(engine, fila, depth, multipv=3):
    board = chess.Board(fila['fen_antes'])
    infos = engine.analyse(board, chess.engine.Limit(depth=depth), multipv=multipv)
    return [{'eval': fmt_eval(cp_blancas(i)), 'linea': linea_es(board, i.get('pv', []))}
            for i in infos]

# ---------------------------------------------------------------- gráficos

COLORES_TABLERO = {
    'square light': '#cdb891', 'square dark': '#7a6248',
    'square light lastmove': '#e0c98a', 'square dark lastmove': '#a3853f',
    'margin': '#2a2620', 'coord': '#b8a888',
}
VERDE, ROJO = '#44703fE0', '#9e3d31E0'

def tablero_svg(fila, orientacion, size=360):
    board = chess.Board(fila['fen_antes'])
    flechas = []
    try:
        jugada = board.parse_san(fila['san'].translate(str.maketrans('RDTAC', 'KQRBN')))
        flechas.append(chess.svg.Arrow(jugada.from_square, jugada.to_square, color=ROJO))
    except ValueError:
        pass
    try:
        mejor = board.parse_san(fila['mejor'].translate(str.maketrans('RDTAC', 'KQRBN')))
        if not flechas or mejor != jugada:
            flechas.append(chess.svg.Arrow(mejor.from_square, mejor.to_square, color=VERDE))
    except ValueError:
        pass
    return chess.svg.board(board, arrows=flechas, size=size, colors=COLORES_TABLERO,
                           orientation=orientacion)

def grafico_svg(filas, criticos):
    W, H, PL, PR, PT, PB, CLAMP = 920, 260, 44, 16, 18, 34, 6.0
    n = len(filas) + 1
    xs = lambda i: PL + i * (W - PL - PR) / max(n - 1, 1)
    ys = lambda ev: PT + (CLAMP - ev) * (H - PT - PB) / (2 * CLAMP)
    evs = [0.15] + [max(-CLAMP, min(CLAMP, f['eval'] / 100)) for f in filas]
    path = f"M {xs(0):.1f} {ys(evs[0]):.1f} " + ' '.join(
        f"L {xs(i):.1f} {ys(e):.1f}" for i, e in enumerate(evs[1:], 1))
    area = path + f" L {xs(n-1):.1f} {ys(-CLAMP):.1f} L {xs(0):.1f} {ys(-CLAMP):.1f} Z"
    grid, marcas = '', ''
    for ev in range(-6, 7, 2):
        yy = ys(ev)
        cls = 'gz' if ev == 0 else 'g'
        grid += f'<line x1="{PL}" y1="{yy:.1f}" x2="{W-PR}" y2="{yy:.1f}" class="{cls}"/>'
        grid += f'<text x="{PL-8}" y="{yy+4:.1f}" text-anchor="end" class="ax">{ev:+d}</text>'
    for mv in range(10, (filas[-1]['num'] // 10) * 10 + 1, 10):
        ply = mv * 2
        if ply < n:
            grid += f'<text x="{xs(ply):.1f}" y="{H-12}" text-anchor="middle" class="ax">{mv}</text>'
    # etiquetas de los críticos, con desplazamiento alterno si se juntan
    idx = {(f['num'], f['blancas']): i + 1 for i, f in enumerate(filas)}
    previos = []
    for f in criticos:
        i = idx[(f['num'], f['blancas'])]
        px, py = xs(i), ys(evs[i])
        dy = 18 if evs[i] >= 0 else -10
        if any(abs(px - q) < 60 for q in previos):
            dy += 14 if dy > 0 else -14
        previos.append(px)
        etq = f"{f['num']}.{'' if f['blancas'] else '..'}{f['san']}"
        marcas += f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="#9e3d31" stroke="#fff" stroke-width="1.5"/>'
        marcas += f'<text x="{px:.1f}" y="{py+dy:.1f}" text-anchor="middle" class="mk">{etq}</text>'
    return f'''<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" role="img">
<style>.g{{stroke:#e2dccc}}.gz{{stroke:#a49b85;stroke-dasharray:4 3}}
.ax{{font:11px ui-monospace,Menlo,monospace;fill:#857d6c}}
.mk{{font:600 11px ui-monospace,Menlo,monospace;fill:#9e3d31}}</style>
<rect x="{PL}" y="{PT}" width="{W-PL-PR}" height="{(H-PT-PB)/2:.1f}" fill="#00000006"/>
{grid}<path d="{area}" fill="#9c6d1e14"/>
<path d="{path}" fill="none" stroke="#26221a" stroke-width="2" stroke-linejoin="round"/>
{marcas}
<text x="{PL}" y="{PT-4}" class="ax">↑ mejor para blancas · eval limitada a ±6</text></svg>'''

# ---------------------------------------------------------------- informe

def construir_html(meta, filas, criticos, detalles, chart, orientacion):
    b = [f for f in filas if f['blancas']]
    n = [f for f in filas if not f['blancas']]
    # perdida recortada a 1000cp por jugada: un mate no visto no debe reventar la media
    acpl = lambda fs: round(sum(min(1000, max(0, f['perdida'])) for f in fs) / max(len(fs), 1))
    graves = lambda fs: sum(1 for f in fs if f['perdida'] >= 200)
    errores = lambda fs: sum(1 for f in fs if 100 <= f['perdida'] < 200)

    secciones = ''
    for f, lineas in zip(criticos, detalles):
        quien = 'blancas' if f['blancas'] else 'negras'
        etq = f"{f['num']}.{'' if f['blancas'] else '..'}{f['san']}"
        lin = ''.join(f'<div class="linea"><span class="e">[{l["eval"]}]</span> {l["linea"]}</div>'
                      for l in lineas)
        secciones += f'''
<section class="momento">
<h2>Jugada {f['num']} · {quien}: <span class="mala">{f['san']}</span>
<span class="ev">({fmt_eval(f['eval'])}, pérdida {f['perdida']} cp)</span></h2>
<div class="fila">
<figure class="board">{tablero_svg(f, orientacion)}<figcaption>Antes de <b>{etq}</b>. En rojo
la jugada de la partida; en verde la preferida del motor, <b>{f['mejor']}</b>.</figcaption></figure>
<div class="variantes"><div class="tag">Variantes del motor</div>{lin}</div>
</div></section>'''

    tabla = ''.join(
        f"<tr><td>{f['num']}{'' if f['blancas'] else '…'}</td><td>{'⬜' if f['blancas'] else '⬛'}</td>"
        f"<td class='mala'>{f['san']}</td><td class='buena'>{f['mejor']}</td>"
        f"<td>{f['perdida']}</td><td>{fmt_eval(f['eval'])}</td></tr>"
        for f in filas if f['perdida'] >= 100)

    return f'''<meta charset="utf-8">
<title>Análisis: {meta['white']} vs {meta['black']} ({meta['date']})</title>
<style>
:root {{ --panel:#f6f3ec; --line:#d8d1bf; --ink:#26221a; --muted:#6b6353;
  --faint:#857d6c; --amber:#9c6d1e; --red:#9e3d31; --green:#44703f; }}
body {{ background:#fff; color:var(--ink); margin:0; padding:0 16px 40px;
  font:16px/1.6 Charter, Georgia, serif; }}
.wrap {{ max-width:780px; margin:0 auto; }}
h1,h2 {{ font-family:'Iowan Old Style', Palatino, Georgia, serif; line-height:1.2; }}
h1 {{ font-size:1.8rem; margin:.3em 0; }}
h2 {{ font-size:1.15rem; margin:1.8em 0 .5em; }}
.eyebrow {{ font:600 .72rem ui-monospace,Menlo,monospace; letter-spacing:.13em;
  text-transform:uppercase; color:var(--amber); padding-top:26px; display:block; }}
.meta {{ color:var(--muted); font-size:.92rem; }}
.ev {{ font:600 .8em ui-monospace,Menlo,monospace; color:var(--faint); }}
.mala {{ color:var(--red); font-family:ui-monospace,Menlo,monospace; font-weight:600; }}
.buena {{ color:var(--green); font-family:ui-monospace,Menlo,monospace; font-weight:600; }}
.stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(140px,1fr));
  gap:10px; margin:20px 0; }}
.stat {{ background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:10px 12px; }}
.stat .k {{ font:600 .68rem ui-monospace,Menlo,monospace; letter-spacing:.09em;
  text-transform:uppercase; color:var(--faint); }}
.stat .v {{ font:600 1.35rem 'Iowan Old Style',Palatino,serif; }}
.stat .v small {{ font-size:.8rem; color:var(--muted); font-weight:400; }}
.chart {{ background:var(--panel); border:1px solid var(--line); border-radius:8px;
  padding:12px 10px 6px; }} .chart svg {{ width:100%; height:auto; display:block; }}
.momento {{ margin-top:8px; }}
.fila {{ display:flex; flex-wrap:wrap; gap:18px; align-items:flex-start; }}
figure.board {{ margin:8px 0; flex:0 0 300px; max-width:320px; }}
figure.board svg {{ width:100%; height:auto; border-radius:6px; }}
figcaption {{ font-size:.82rem; color:var(--muted); line-height:1.45; margin-top:6px; }}
.variantes {{ flex:1 1 280px; min-width:260px; }}
.tag {{ font:600 .68rem ui-monospace,Menlo,monospace; letter-spacing:.11em;
  text-transform:uppercase; color:var(--faint); margin:10px 0 6px; }}
.linea {{ background:var(--panel); border-radius:5px; padding:7px 10px; margin:6px 0;
  font:.8rem ui-monospace,Menlo,monospace; color:var(--muted); }}
.linea .e {{ color:var(--amber); font-weight:600; }}
table {{ border-collapse:collapse; width:100%; font-size:.85rem; margin:10px 0;
  font-variant-numeric:tabular-nums; }}
th,td {{ text-align:left; padding:5px 10px; border-bottom:1px solid var(--line); }}
th {{ font:600 .68rem ui-monospace,Menlo,monospace; letter-spacing:.09em;
  text-transform:uppercase; color:var(--faint); }}
footer {{ margin-top:40px; border-top:1px solid var(--line); padding-top:12px;
  font-size:.8rem; color:var(--faint); }}
@page {{ size:A4; margin:0; }}
.momento,.chart,.stat,figure.board {{ break-inside:avoid; page-break-inside:avoid; }}
h1,h2 {{ break-after:avoid; page-break-after:avoid; }}
</style>
<div class="wrap">
<span class="eyebrow">Informe automático · Stockfish prof. {meta['depth']}–{meta['depth_critica']}</span>
<h1>{meta['white']} ({meta['whiteelo']}) — {meta['black']} ({meta['blackelo']}) · {meta['result']}</h1>
<p class="meta">{meta['event']} · {meta['date']} · {meta['opening']} ({meta['eco']}) ·
{meta['timecontrol']} · {meta['termination']}</p>
<div class="stats">
<div class="stat"><div class="k">Pérdida media ⬜</div><div class="v">{acpl(b)} <small>cp</small></div></div>
<div class="stat"><div class="k">Pérdida media ⬛</div><div class="v">{acpl(n)} <small>cp</small></div></div>
<div class="stat"><div class="k">Graves (≥2 pts)</div><div class="v">{graves(b)} <small>vs {graves(n)}</small></div></div>
<div class="stat"><div class="k">Errores (1–2 pts)</div><div class="v">{errores(b)} <small>vs {errores(n)}</small></div></div>
</div>
<div class="chart">{chart}</div>
<p class="meta">Evaluación tras cada jugada (positivo = mejor para blancas). Los puntos marcan
los momentos críticos detallados abajo.</p>
{secciones}
<h2>Todas las jugadas con pérdida ≥ 100 cp</h2>
<table><tr><th>Nº</th><th></th><th>Jugada</th><th>Mejor</th><th>Pérdida cp</th><th>Eval tras</th></tr>{tabla}</table>
<footer>Generado por analizar_partida.py · Stockfish + python-chess ·
{datetime.now().strftime('%Y-%m-%d %H:%M')} · Evaluaciones en centipeones desde la
perspectiva de blancas. La narrativa de entrenador se pide aparte, con este informe delante.</footer>
</div>'''

# ---------------------------------------------------------------- PDF (WebKit)

HTML2PDF_SWIFT = r'''
import Cocoa
import WebKit
let args = CommandLine.arguments
let htmlURL = URL(fileURLWithPath: args[1])
let outURL = URL(fileURLWithPath: args[2])
let app = NSApplication.shared
app.setActivationPolicy(.prohibited)
let paper = NSSize(width: 595.2, height: 841.8)
let webView = WKWebView(frame: NSRect(x: 0, y: 0, width: 780, height: 1000))
let window = NSWindow(contentRect: webView.frame, styleMask: [.borderless], backing: .buffered, defer: false)
window.contentView = webView
final class D: NSObject, WKNavigationDelegate {
    func webView(_ w: WKWebView, didFinish n: WKNavigation!) {
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
            let info = NSPrintInfo()
            info.paperSize = paper
            info.topMargin = 36; info.bottomMargin = 40; info.leftMargin = 34; info.rightMargin = 34
            info.horizontalPagination = .fit; info.verticalPagination = .automatic
            info.jobDisposition = .save
            info.dictionary()[NSPrintInfo.AttributeKey.jobSavingURL] = outURL
            let op = w.printOperation(with: info)
            op.showsPrintPanel = false; op.showsProgressPanel = false
            op.view?.frame = NSRect(origin: .zero, size: paper)
            op.runModal(for: window, delegate: nil, didRun: nil, contextInfo: nil)
            var tries = 0
            func check() {
                if FileManager.default.fileExists(atPath: outURL.path) { print("OK"); exit(0) }
                tries += 1
                if tries > 60 { exit(1) }
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { check() }
            }
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.0) { check() }
        }
    }
    func webView(_ w: WKWebView, didFail n: WKNavigation!, withError e: Error) { exit(1) }
}
let d = D()
webView.navigationDelegate = d
webView.loadFileURL(htmlURL, allowingReadAccessTo: htmlURL.deletingLastPathComponent())
app.run()
'''

def html_a_pdf(html_path, pdf_path):
    if not shutil.which('swiftc'):
        print('  (swiftc no disponible: me salto el PDF, queda el HTML)')
        return False
    os.makedirs(CACHE, exist_ok=True)
    binario = os.path.join(CACHE, 'html2pdf')
    fuente = os.path.join(CACHE, 'html2pdf.swift')
    if not os.path.exists(binario):
        with open(fuente, 'w') as f:
            f.write(HTML2PDF_SWIFT)
        print('  Compilando conversor PDF (solo la primera vez)...')
        subprocess.run(['swiftc', '-O', fuente, '-o', binario], check=True,
                       capture_output=True)
    r = subprocess.run([binario, html_path, pdf_path], capture_output=True, timeout=120)
    return r.returncode == 0 and os.path.exists(pdf_path)

# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description='Informe cuantitativo de una partida (PGN).')
    ap.add_argument('pgn', help='fichero .pgn (vale con anotaciones de chess.com/lichess)')
    ap.add_argument('--depth', type=int, default=20, help='profundidad por jugada (def. 20)')
    ap.add_argument('--depth-critica', type=int, default=24, help='profundidad en críticos (def. 24)')
    ap.add_argument('--salida', default=SALIDA_DEFECTO, help='directorio de salida')
    ap.add_argument('--sin-pdf', action='store_true', help='generar solo el HTML')
    ap.add_argument('--escritorio', action='store_true', help='copiar el PDF al Escritorio')
    ap.add_argument('--yo', help='tu nombre en el PGN, para orientar los tableros desde tu bando '
                                 '(por defecto se detecta con los alias conocidos)')
    args = ap.parse_args()

    with open(args.pgn, encoding='utf-8', errors='replace') as f:
        game = chess.pgn.read_game(f)
    if game is None:
        sys.exit('No se pudo leer ninguna partida del PGN.')
    h = game.headers
    meta = {
        'white': h.get('White', '¿?'), 'black': h.get('Black', '¿?'),
        'whiteelo': h.get('WhiteElo', '—'), 'blackelo': h.get('BlackElo', '—'),
        'result': h.get('Result', '*'), 'date': h.get('Date', '¿?').replace('.', '-'),
        'event': h.get('Event', ''), 'eco': h.get('ECO', '—'),
        'opening': h.get('Opening', h.get('ECOUrl', '').rsplit('/', 1)[-1].replace('-', ' ') or '—'),
        'timecontrol': h.get('TimeControl', '—'), 'termination': h.get('Termination', ''),
        'depth': args.depth, 'depth_critica': args.depth_critica,
    }

    # Orientación de los tableros: desde el bando de Ramón si juega; si no, blancas.
    alias = {a.lower() for a in MIS_ALIAS} | ({args.yo.lower()} if args.yo else set())
    if meta['black'].lower() in alias:
        orientacion = chess.BLACK
    else:
        orientacion = chess.WHITE

    stockfish = shutil.which('stockfish') or '/opt/homebrew/bin/stockfish'
    engine = chess.engine.SimpleEngine.popen_uci(stockfish)
    engine.configure({'Threads': 4, 'Hash': 256})
    try:
        print(f"Analizando {meta['white']} vs {meta['black']} (prof. {args.depth})...")
        filas = analizar(game, engine, args.depth)
        criticos = momentos_criticos(filas)
        print(f"Momentos críticos: {len(criticos)} — profundizando a {args.depth_critica}...")
        detalles = [profundizar(engine, f, args.depth_critica) for f in criticos]
    finally:
        engine.quit()

    chart = grafico_svg(filas, criticos)
    html = construir_html(meta, filas, criticos, detalles, chart, orientacion)

    os.makedirs(args.salida, exist_ok=True)
    base = f"{meta['date']}_{slug(meta['white'])}_vs_{slug(meta['black'])}"
    ruta = os.path.join(args.salida, base)
    sufijo, i = '', 2
    while os.path.exists(ruta + sufijo + '.html'):
        sufijo, i = f'-{i}', i + 1
    ruta += sufijo
    with open(ruta + '.html', 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"HTML: {ruta}.html")

    if not args.sin_pdf:
        if html_a_pdf(ruta + '.html', ruta + '.pdf'):
            print(f"PDF:  {ruta}.pdf")
            if args.escritorio:
                destino = os.path.expanduser(f"~/Desktop/Analisis ajedrez {base}.pdf")
                shutil.copy(ruta + '.pdf', destino)
                print(f"Copia: {destino}")
        else:
            print('El PDF no se pudo generar; el HTML está disponible.')

    # resumen por consola
    bl = [f for f in filas if f['blancas']]
    ng = [f for f in filas if not f['blancas']]
    acpl = lambda fs: round(sum(min(1000, max(0, x['perdida'])) for x in fs) / max(len(fs), 1))
    print(f"\nResumen: ACPL ⬜{acpl(bl)} ⬛{acpl(ng)} · críticos: " + ', '.join(
        f"{f['num']}.{'' if f['blancas'] else '..'}{f['san']} ({f['perdida']}cp)" for f in criticos))

if __name__ == '__main__':
    main()
