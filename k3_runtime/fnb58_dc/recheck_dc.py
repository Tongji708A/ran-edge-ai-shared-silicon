"""Check the archived tables in a scratch directory, without changing the originals."""
import json,sys,subprocess,shutil,tempfile,hashlib,statistics as st,math
from pathlib import Path as P
here=P(__file__).resolve().parent
for d in sorted(here.glob('k3dc_20*')):
    with tempfile.TemporaryDirectory() as tmp:
        dest=P(tmp)/d.name
        shutil.copytree(d,dest)
        (dest/'summary.json').unlink()
        subprocess.run([sys.executable,'-B',str(here/'reduce_fnb.py'),d.name],cwd=dest,check=True,timeout=15,stdout=subprocess.DEVNULL)
        doc=json.loads((dest/'summary.json').read_text())
        assert doc==json.loads((d/'summary.json').read_text())
        print(d.name,doc['crc_valid_frames'],'frames pass')
        for mode in sorted(set(r['arm'] for r in doc['runs'])):
            rr=[r for r in doc['runs'] if r['arm']==mode]
            assert len(rr)==(4 if mode=='idle' or 'uJ' in rr[0] else 3)
            print(mode,'W',min(r['W'] for r in rr),max(r['W'] for r in rr))
            if 'uJ' in rr[0]:print('uJ median',st.median(r['uJ'] for r in rr))
            if 'late' in rr[0]:print('late',sum(r['late'] for r in rr))
            if 'fragments' in rr[0]:print('fragments',sum(r['fragments'] for r in rr),'cross',sum(r['cross'] for r in rr))
            if mode=='paced':
                for r in rr:
                    vals=[float(v) for v in (d/('%s_paced.us'%r['rep'])).read_text().splitlines()][1:]
                    print('p99 release to result, us',500+sorted(vals)[math.ceil(len(vals)*.99)-1])
print('Verified local summaries from raw records.')
