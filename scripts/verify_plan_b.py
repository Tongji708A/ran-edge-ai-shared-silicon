"""Verify the IEEE float sequence and citation-to-caption page lags."""
from pathlib import Path
import re
import subprocess

def extract(stem):
    raw = subprocess.check_output(['pdftotext', '-enc', 'UTF-8', '-raw', stem+'.pdf', '-']).decode('utf8').replace('\r','')
    pages = raw.rstrip().split('\f')
    log = Path(stem+'.log').read_text(errors='replace')
    print(stem, len(pages), 'pages, ??',raw.count('??'), 'overfull',log.count('Overfull'), 'undefined',log.count('undefined'))
    assert 'Output written on' in log and '??' not in raw
    assert not re.search(r'Overfull|undefined|multiply defined|Rerun to get', log, re.I)
    return pages

def check():
    name='paper_oran_6g_accelerators_ieee'
    pages=extract(name)
    aux=Path(name+'.aux').read_text(encoding='utf8')
    # Captions are located from the PDF, then checked against the label pages.
    # Remove caption identifiers from the search for body references.
    body=[re.sub(r'(?m)^(?:Fig\. \d+\.|TABLE [IVX]+$)', '', p) for p in pages]
    lags=[]
    print('Float   First   Placed   Lag')
    for kind, num, page in re.findall(r'\\newlabel\{(fig|tab):[^}]+\}\{\{(\w+)\}\{(\d+)\}',aux):
        prefix = r'Fig\.' if kind=='fig' else 'Table'
        cap = r'^Fig\. '+num+r'\.' if kind=='fig' else r'^TABLE '+num+'$'
        hits=[i for i,p in enumerate(pages,1) if re.search(cap,p,re.M)]
        cites=[i for i,p in enumerate(body,1) if re.search(prefix+r'\s*'+num+r'\b',p)]
        if hits!=[int(page)] or not cites:
            raise ValueError((kind,num,page,hits,cites))
        lag=hits[0]-cites[0]
        print(f'{kind} {num:<4}{cites[0]:4}{hits[0]:8}{lag:7}')
        lags.append(lag)
    assert len(lags)==18, 'Expected 11 figures and 7 tables'
    print('>=2',sum(n>=2 for n in lags),'/',len(lags), 'same',lags.count(0),'adjacent',sum(abs(n)==1 for n in lags))
    keys=[i for i,p in enumerate(pages,1) if re.search(r'^Measurement Boundaries\nSparse T5',p,re.M)]
    print('Measurement Boundaries', keys)
    assert len(keys)==1 and re.search(r'^Fig\. 4\.',pages[keys[0]-1],re.M)
    assert max(map(abs,lags))<=1
    assert len(pages) in (15,16)
    supp=extract('supplement_plan_b')
    assert 6<=len(supp)<=9
    s_aux=Path('supplement_plan_b.aux').read_text(encoding='utf8')
    for kind,n in [('tab',9),('fig',2)]:
        nums=re.findall(r'\\newlabel\{'+kind+r':[^}]+\}\{\{S(\d+)\}',s_aux)
        assert nums==[str(i+1) for i in range(n)],nums
if __name__=='__main__':
    check()
