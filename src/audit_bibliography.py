import argparse
import concurrent.futures
import datetime
import json
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parents[1]
LITERATURE = ROOT/'data/literature/chiral_interacting'


def references(path):
    return {key:entry for key,entry in re.findall(r'\\bibitem\{([^}]+)\}([^\n]+)',path.read_text(encoding='utf8'))
            if key != 'supp'}


def lookup(item):
    key, entry = item
    identifier = re.search(r'https://doi.org/([^}]+)',entry)
    journal_year = int(re.search(r'\((\d{4})\)',entry).group(1))
    if identifier:
        doi = identifier.group(1)
        source = 'https://api.crossref.org/works/'+doi
        for attempt in range(3):
            try:
                reply = requests.get(source,timeout=15)
                reply.raise_for_status()
                work = reply.json()['message']
                break
            except (ValueError, requests.RequestException):
                if attempt == 2:
                    raise
        assert work['DOI'].lower() == doi.lower()
        dates = {name:work[name]['date-parts'][0] for name in ('published-print','published-online','published','accepted') if name in work}
        assert any(date[0]==journal_year for date in dates.values()), (key,dates,journal_year)
        volume = re.search(r'\\textbf\{([^}]+)\}',entry)
        if volume:
            assert volume.group(1) == work['volume'], (key,volume.group(1),work.get('volume'))
        return key, dict(identifier=doi,title=work['title'][0],authors=[dict(given=author.get('given',''),family=author.get('family','')) for author in work['author']],
                         cited_year=journal_year,dates=dates,source=source,journal=work['container-title'][0],
                         volume=work.get('volume'),pages=work.get('page'),article_number=work.get('article-number'),
                         publisher_url=work.get('resource',{}).get('primary',{}).get('URL'))
    source = re.search(r'https://arxiv.org/abs/([^}]+)',entry)
    arxiv_id = source.group(1)
    url = source.group(0)
    reply = requests.get(url,timeout=20)
    reply.raise_for_status()
    soup = BeautifulSoup(reply.content,'html.parser')
    def meta(field):
        return [element['content'] for element in soup.select(f'meta[name=citation_{field}]')]
    assert re.sub(r'v\d+$','',arxiv_id) == meta('arxiv_id')[0] and int(meta('date')[0][:4])==journal_year
    return key, dict(identifier=arxiv_id,source=url,title=meta('title')[0],authors=meta('author'),
                     cited_year=journal_year,submission_date=meta('date')[0],journal_reference=meta('journal_title'),doi=meta('doi'))


def main(smoke):
    primary = references(ROOT/'article/references.tex')
    supplement = references(ROOT/'article/supp_references.tex')
    all_items = {**supplement,**primary}
    if smoke:
        all_items = {key:all_items[key] for key in ('vardhan','zhang','giuliani')}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        records = dict(pool.map(lookup,all_items.items()))
    if not smoke:
        report = dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      main_keys=list(primary),supplement_keys=list(supplement),records=records)
        (LITERATURE/'main_reference_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(len(records),'verified identifiers;',len(primary),'works cited in the Letter')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='Check bibliographic metadata against Crossref and arXiv.')
    parser.add_argument('mode',choices=('smoke','full'))
    main(parser.parse_args().mode=='smoke')
