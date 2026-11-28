"""Check the staged publication and static site without network access."""
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlsplit, unquote
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCE_HASHES = {
    'benchmark.py': '00ff874bccede44bc8f23c888144ded8e5ebbd86c64275ecb6f639e4a69ca742',
    'benchmark-protocol.json': '74bb16731bb923d30b3bc83b5511319a2dda85e8e678764830dc69c50909c05b',
}


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links=[]; self.ids=[]

    def handle_starttag(self, tag, attrs):
        attrs=dict(attrs)
        if 'id' in attrs:self.ids.append(attrs['id'])
        for key in ('href','src'):
            if key in attrs:self.links.append(attrs[key])


def check():
    result=subprocess.run(['git','ls-files','--cached','-z'],cwd=ROOT,capture_output=True,check=True)
    files=[p for p in result.stdout.decode().split('\0') if p]
    if not files:raise ValueError('No staged/tracked publication files')
    allowed={'README.md','.gitignore','.gitattributes','benchmark.py','benchmark-protocol.json','requirements-benchmark.txt',
             'test_benchmark.py','verify_benchmark_results.py','bay-area-microclimate.ipynb','scripts/verify_publication.py'}
    for relative in files:
        if relative not in allowed and not relative.startswith('docs/'):
            raise ValueError('Unexpected public path: '+relative)
        if Path(relative).suffix.lower() in {'.csv','.zip','.bin','.grib2','.pyc'}:
            raise ValueError('Detailed data/archive forbidden in publication: '+relative)
        text=(ROOT/relative).read_text(encoding='utf-8',errors='replace')
        if re.search(r'\bhf_[A-Za-z0-9]{20,}\b|\bgh[pousr]_[A-Za-z0-9]{25,}\b|\bAKIA[A-Z0-9]{16}\b|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',text):
            raise ValueError('Credential-like material: '+relative)
        if re.search(r'[A-Za-z]:[\\/]+Users[\\/]+[A-Za-z0-9_. -]+',text):
            raise ValueError('Local Windows home path: '+relative)
    for name,digest in SOURCE_HASHES.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Frozen scientific source changed: '+name)
        staged=subprocess.run(['git','show',':'+name],cwd=ROOT,capture_output=True,check=True).stdout
        if hashlib.sha256(staged).hexdigest()!=digest:
            raise ValueError('Git newline conversion changed frozen scientific bytes: '+name)
    notebook=json.loads((ROOT/'bay-area-microclimate.ipynb').read_text(encoding='utf-8'))
    if any(c.get('outputs') or c.get('execution_count') is not None for c in notebook['cells']):
        raise ValueError('Public notebook must have no executed output')
    pages=sorted((ROOT/'docs').glob('*.html'))
    parsed={}
    for path in pages:
        parser=Links();parser.feed(path.read_text(encoding='utf-8'));parsed[path.resolve()]=parser
        if len(parser.ids)!=len(set(parser.ids)):raise ValueError('Duplicate HTML IDs: '+path.name)
    links=0
    for path,parser in parsed.items():
        for href in parser.links:
            url=urlsplit(href)
            if url.scheme or url.netloc:continue
            target=(path.parent/unquote(url.path)).resolve() if url.path else path
            if not target.is_relative_to(ROOT.resolve()):raise ValueError('Link escapes repository: '+href)
            if not target.exists():raise ValueError('Missing link target: '+str(path.name)+' -> '+href)
            if url.fragment and target in parsed and url.fragment not in parsed[target].ids:
                raise ValueError('Missing fragment: '+href)
            links+=1
    summary=json.loads((ROOT/'docs/data/aggregate-results.json').read_text())
    if len(summary['scores'])!=30:raise ValueError('Expected all 30 recorded aggregate score rows')
    def inspect(value):
        if isinstance(value,dict):
            if set(value)&{'obs_c','local_date','valid_utc','gfs_bilinear_c'}:
                raise ValueError('Detailed forecast/observation keys in public aggregate JSON')
            for v in value.values():inspect(v)
        elif isinstance(value,list):
            for v in value:inspect(v)
    inspect(summary)
    receipt=json.loads((ROOT/'docs/data/remote-checksums.json').read_text())
    if not receipt['all_prepared_files_match'] or sum(r['match'] is True for r in receipt['files'])!=36:
        raise ValueError('Incomplete remote checksum evidence')
    return {'status':'passed','publication_files':len(files),'html_pages':len(pages),'local_links_checked':links,
            'scientific_source_hashes':'unchanged','executed_notebook_outputs':0,'detailed_data_files':0,
            'aggregate_score_rows':30,'remote_sha256_matches':36,'network_operations':0}


if __name__=='__main__':print(json.dumps(check(),indent=2))
