"""Importa los cinco paquetes corregidos de NLP y reconstruye navegación y búsqueda.

Uso: python tools/import_corrected_nlp.py --source /ruta/paquetes_descomprimidos
La fuente contiene class-1/ ... class-5/, con notebooks y recursos relativos.
No ejecuta código docente ni entrenamientos.
"""
from pathlib import Path
from copy import deepcopy
from collections import defaultdict
from urllib.parse import urlsplit
import argparse, base64, hashlib, html, json, re, shutil
from bs4 import BeautifulSoup
from pygments import highlight
from pygments.lexers import PythonLexer
from pygments.formatters import HtmlFormatter
from editorial import render

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
NEW = [
    ('fundamentos-nlp', 'Fundamentos del NLP: del texto a los embeddings'),
    ('word2vec', 'Word2Vec: aprender representaciones a partir del contexto'),
    ('glove', 'GloVe: de las coocurrencias a la geometría aprendida'),
    ('fasttext', 'fastText: composición subléxica, entrenamiento y límites de las palabras nuevas'),
    ('redes-convolucionales', 'Redes convolucionales: del vecindario local a una predicción verificable'),
]
OLD = {
    'clase-02-1-introduccion-al-nlp-parte-1-word2vec.html': 'clase-02-word2vec.html',
    'clase-03-1-introduccion-al-nlp-parte-2-glove.html': 'clase-03-glove.html',
    'clase-04-1-introduccion-al-nlp-parte-3-fasttext.html': 'clase-04-fasttext.html',
    'clase-05-1-2-redes-convolucionales-v2.html': 'clase-05-redes-convolucionales.html',
    'clase-05-1-2-redes-convolucionales-v2-recurso-2.html': 'clase-05-redes-convolucionales.html',
}

def text(value):
    return ''.join(value) if isinstance(value, list) else str(value)

def material_links(fragment, prefix):
    s = BeautifulSoup(fragment, 'html.parser')
    for el, attr in [('img', 'src'), ('a', 'href'), ('iframe', 'src')]:
        for tag in s.find_all(el):
            value = tag.get(attr, '')
            if value and not value.startswith(('#', '/')) and not urlsplit(value).scheme:
                tag[attr] = prefix + value
    for im in s.find_all('img'):
        im['loading'] = 'lazy'
        im['decoding'] = 'async'
    for font in s.find_all('font'):
        font.attrs.pop('color', None)
        font.unwrap()
    return str(s)

def notebook_html(nb, prefix, number):
    sections, plots, count = [], [], 0
    for index, cell in enumerate(nb['cells']):
        source = text(cell['source'])
        if cell['cell_type'] == 'markdown':
            fragment = BeautifulSoup(material_links(render(source), prefix), 'html.parser')
            if index == 0 and fragment.h1:
                fragment.h1.decompose()
            sections.append(f'<section class="cell" data-notebook-cell="{index}">{fragment}</section>')
        elif cell['cell_type'] == 'code':
            code = highlight(source, PythonLexer(), HtmlFormatter())
            result = f'<section class="cell" data-notebook-cell="{index}"><details class="source-code"><summary>Código Python</summary><button class="copy-code" type="button">Copiar código</button>{code}</details>'
            for output in cell.get('outputs', []):
                data = output.get('data', {})
                if output.get('output_type') == 'stream':
                    result += '<div class="output"><pre>' + html.escape(text(output['text'])) + '</pre></div>'
                elif 'application/vnd.plotly.v1+json' in data:
                    count += 1
                    ident = f'plot-{number}-{count}'
                    payload = json.dumps(data['application/vnd.plotly.v1+json'], ensure_ascii=False).replace('<', '\\u003c')
                    result += f'<div class="output"><div id="{ident}" class="plotly-graph-div" role="img" aria-label="Visualización interactiva del laboratorio"></div></div>'
                    plots.append(f'{{const p={payload};Plotly.newPlot("{ident}",p.data,p.layout,{{responsive:true}}).then(()=>{{if(p.frames)Plotly.addFrames("{ident}",p.frames);}});}}')
                elif 'text/html' in data:
                    fragment = BeautifulSoup(text(data['text/html']), 'html.parser')
                    for style in fragment.find_all('style'):
                        style.decompose()
                    result += '<div class="output">' + str(fragment) + '</div>'
                elif 'image/png' in data:
                    result += '<div class="output"><img alt="Resultado calculado del laboratorio" loading="lazy" src="data:image/png;base64,' + text(data['image/png']).replace('\n', '') + '"/></div>'
                elif 'text/plain' in data:
                    result += '<div class="output"><pre>' + html.escape(text(data['text/plain'])) + '</pre></div>'
                elif output.get('output_type') == 'error':
                    raise ValueError('Salida de error en notebook corregido')
            sections.append(result + '</section>')
    body = BeautifulSoup('\n'.join(sections), 'html.parser')
    toc = []
    existing = {tag['id'] for tag in body.find_all(id=True)}
    for i, heading in enumerate(body.find_all(re.compile('^h[1-6]$'))):
        ident = heading.get('id', f'seccion-{i}')
        while not heading.get('id') and ident in existing:
            ident += '-h'
        heading['id'] = ident
        existing.add(ident)
        toc.append(f'<a href="#{ident}">{html.escape(heading.get_text(" ", strip=True))}</a>')
    return str(body), ''.join(toc), '\n'.join(plots)

def run(source):
    catalog_path = ROOT / 'reports/catalogo.json'
    catalog = [c for c in json.loads(catalog_path.read_text()) if c['filename'] not in OLD and c['filename'] not in {f'clase-{i:02d}-{slug}.html' for i, (slug, _) in enumerate(NEW, 1)}]
    template = BeautifulSoup((DOCS / 'nlp/clase-06-6-mecanismos-de-atencion-parte-1-v2.html').read_text(), 'html.parser')
    footer = str(template.main.footer)
    plotly_dir = DOCS / 'assets/nlp'
    plotly_dir.mkdir(parents=True, exist_ok=True)
    example = BeautifulSoup((source / 'class-2/Animacion_CBOW.html').read_text(), 'html.parser')
    library = next(t.get_text() for t in example.find_all('script') if 'plotly.js v' in t.get_text()[:100])
    (plotly_dir / 'plotly.min.js').write_text(library)
    additions = []
    for i, (slug, title) in enumerate(NEW, 1):
        src = source / f'class-{i}'
        dest = DOCS / f'materiales/nlp/clase-{i:02d}'
        shutil.copytree(src, dest, dirs_exist_ok=True)
        # Compartir Plotly en las páginas HTML auxiliares del sitio.
        for page in dest.glob('*.html'):
            s = BeautifulSoup(page.read_text(), 'html.parser')
            for script in s.find_all('script'):
                if 'plotly.js v' in script.get_text()[:100]:
                    script.clear()
                    script['src'] = '../../../assets/nlp/plotly.min.js'
            page.write_text(str(s))
        notebook = next(src.glob('*.ipynb'))
        nb = json.loads(notebook.read_text())
        name = f'clase-{i:02d}-{slug}.html'
        item = {'class': str(i), 'title': f'{i:02d} · {title}', 'slug': slug, 'annex': 'False', 'filename': name}
        additions.append(item)
        prefix = f'../materiales/nlp/clase-{i:02d}/'
        body, toc, plots = notebook_html(nb, prefix, i)
        page = deepcopy(template)
        page.title.string = item['title'] + ' · Jacobo León Juárez'
        page.main.clear()
        main = f'<header class="hero"><div class="eyebrow">Procesamiento del Lenguaje Natural y Reconocimiento del Habla · Clase {i:02d}</div><h1>{html.escape(item["title"])}</h1><div class="toolbar"><button id="expand">Mostrar código</button><button id="collapse">Plegar código</button><button id="print">Imprimir / PDF</button><a download href="{prefix}{notebook.name}">Descargar notebook</a><a href="https://github.com/leonCTFHTB/NLP-ASR-ML-DL-2026/tree/main/docs/materiales/nlp/clase-{i:02d}">Materiales de la clase ↗</a></div><details class="page-toc"><summary>En esta página</summary>{toc}</details></header>{body}<div class="pager"></div>{footer}'
        page.main.append(BeautifulSoup(main, 'html.parser'))
        for old in page.body.find_all('script', recursive=False):
            old.decompose()
        for url in ['../assets/nlp/plotly.min.js', '../assets/site.js']:
            script = page.new_tag('script', src=url)
            page.body.append(script)
        script = page.new_tag('script')
        script.string = plots
        page.body.append(script)
        (DOCS / 'nlp' / name).write_text(str(page))
    catalog = additions + catalog
    catalog.sort(key=lambda c: (0 if c.get('subject', 'nlp') == 'nlp' else 1, int(c['class'])))
    # Conservar el orden y la agrupación de las otras materias del índice existente.
    home = BeautifulSoup((DOCS / 'index.html').read_text(), 'html.parser')
    ordered = []
    for a in home.select('#indice a[href]'):
        item = next((c for c in catalog if c['filename'] == Path(urlsplit(a['href']).path).name), None)
        if item and item not in ordered:
            ordered.append(item)
    catalog = additions + [c for c in ordered if c not in additions]
    for old in OLD:
        (DOCS / 'nlp' / old).unlink(missing_ok=True)
    if home.find(id='clase-01'):
        home.find(id='clase-01').decompose()
    for i in range(2, 6):
        article = home.find(id=f'clase-{i:02d}')
        if i < 5:
            article.decompose()
        else:
            for li in list(article.find_all('li')):
                if Path(urlsplit(li.a['href']).path).name in OLD or Path(urlsplit(li.a['href']).path).name == additions[4]['filename']:
                    li.decompose()
            article.h3.string = NEW[4][1]
            li = home.new_tag('li')
            a = home.new_tag('a', href='nlp/' + additions[4]['filename'])
            a.string = additions[4]['title']
            li.append(a)
            article.ul.insert(0, li)
    anchor = home.find(id='clase-05')
    for item in additions[:4]:
        i = int(item['class'])
        article = BeautifulSoup(f'<article class="catalog-row" id="clase-{i:02d}"><span class="number">{i:02d}</span><div><h3>{html.escape(NEW[i-1][1])}</h3><ul><li><a href="nlp/{item["filename"]}">{html.escape(item["title"])}</a></li></ul></div></article>', 'html.parser').article
        anchor.insert_before(article)
    home.select_one('.hero-actions .primary')['href'] = 'nlp/' + additions[0]['filename']
    for p in home.select('.intro-grid p'):
        if 'páginas publicadas de clases y complementos' in p.get_text():
            count = sum(c['filename'].startswith('clase-') and not c.get('subject') for c in catalog)
            p.string = f'{len(list((DOCS / "nlp").glob("*.html"))) - 1} páginas publicadas de clases y complementos, con teoría, código y recursos visuales. Incluye el notebook de Whisper de la clase 17.'
    (DOCS / 'index.html').write_text(str(home))
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + '\n')
    # Construir los primeros cinco capítulos desde el catálogo y mantener complementos.
    chapter_html = []
    for i, (_, title) in enumerate(NEW, 1):
        links = ''.join(f'<a href="nlp/{c["filename"]}">{html.escape(c["title"])}</a>' for c in catalog if int(c['class']) == i and c['filename'] in {x.name for x in (DOCS / 'nlp').glob('*.html')})
        chapter_html.append(f'<details class="chapter"><summary>{i:02d} · {html.escape(title)}</summary>{links}</details>')
    for path in DOCS.rglob('*.html'):
        if path.is_relative_to(DOCS / 'materiales'):
            continue
        s = BeautifulSoup(path.read_text(), 'html.parser')
        nav = s.select_one('nav[aria-label="Clases"]')
        if nav:
            group = nav.select_one('.subject-group')
            for chapter in list(group.select('.chapter')):
                if re.match(r'0[1-5] · ', chapter.summary.get_text(' ', strip=True)):
                    chapter.decompose()
            content = BeautifulSoup(''.join(chapter_html), 'html.parser')
            for chapter in reversed(list(content.contents)):
                group.insert(1, chapter)
            for a in nav.select('a[href]'):
                name = Path(urlsplit(a['href']).path).name
                if path.parent.name in ['nlp', 'pytorch', 'mla'] and a['href'].startswith('nlp/'):
                    a['href'] = '../' + a['href']
                a.attrs.pop('aria-current', None)
                a['class'] = [v for v in a.get('class', []) if v != 'active']
                if name == path.name:
                    a['aria-current'] = 'page'
                    a['class'].append('active')
                    a.find_parent('details', class_='chapter')['open'] = ''
                    a.find_parent('details', class_='subject-group')['open'] = ''
        for a in s.find_all('a', href=True):
            u = urlsplit(a['href'])
            if not u.scheme and Path(u.path).name in OLD:
                a['href'] = a['href'].replace(Path(u.path).name, OLD[Path(u.path).name]).split('#')[0]
        if path.parent.name == 'nlp' and path.name in {c['filename'] for c in catalog}:
            nlp = [c for c in catalog if (DOCS / 'nlp' / c['filename']).exists()]
            index = next(i for i, c in enumerate(nlp) if c['filename'] == path.name)
            pager = s.select_one('.pager')
            if pager:
                pager.clear()
                for offset, left, right in [(-1, '← ', ''), (1, '', ' →')]:
                    j = index + offset
                    if 0 <= j < len(nlp):
                        a = s.new_tag('a', href=nlp[j]['filename'])
                        a.string = left + nlp[j]['title'] + right
                        pager.append(a)
        path.write_text(str(s))
    entries = []
    for item in catalog:
        path = next(p for p in DOCS.rglob(item['filename']) if not p.is_relative_to(DOCS / 'materiales'))
        s = BeautifulSoup(path.read_text(), 'html.parser')
        main = s.main
        for tag in main.select('script, style, footer, .pager, .toolbar, .page-toc'):
            tag.decompose()
        entries.append({**item, 'url': str(path.relative_to(DOCS)), 'text': main.get_text(' ', strip=True)})
    search = DOCS / 'assets/search-index.js'
    search.write_text('window.BOOK_SEARCH=' + json.dumps(entries, ensure_ascii=False).replace('<', '\\u003c') + ';\n')
    version = hashlib.sha256(search.read_bytes()).hexdigest()[:12]
    for path in DOCS.rglob('*.html'):
        if path.is_relative_to(DOCS / 'materiales'):
            continue
        raw = path.read_text()
        raw = re.sub(r'(assets/search-index\.js)(?:\?v=[a-f0-9]+)?', rf'\1?v={version}', raw)
        path.write_text(raw)
    print(json.dumps({'classes': len(additions), 'catalog_pages': len(catalog), 'removed_pages': list(OLD), 'source_code_executed': False}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    run(parser.parse_args().source.resolve())
