"""Fetch Morita's description file of the 24-state, 4-symbol universal reversible Turing machine.
  python scripts/fetch_morita_table.py                    download the PDF (about 19 MB), check it, extract the file
  python scripts/fetch_morita_table.py Morita_URTM.pdf    use a copy of the PDF that you already have
The description file urtm24-4.txt is an attachment of the PDF of K. Morita, "Constructing small universal
reversible Turing machines", Hiroshima University Institutional Repository, record 2000034
(https://hiroshima.repo.nii.ac.jp/records/2000034).  It is not redistributed with this repository.
The PDF is accepted only if its SHA-256 equals the value below (the same value is recorded by
github.com/yokoyama-lab/small-machine-zoo).  Writes data/urtm24-4.txt.  Needs PyMuPDF."""
import hashlib, os, sys, urllib.request
URL = 'https://hiroshima.repo.nii.ac.jp/record/2000034/files/Morita_URTM.pdf'
SHA256 = 'e36b9edd31d80d52d6f4cdc7433510e4c1ff3d9cf0359386ae3d3bd63f4b9524'
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = os.path.join(ROOT, 'data'); os.makedirs(out, exist_ok=True)
pdf = sys.argv[1] if len(sys.argv) > 1 else os.path.join(out, 'Morita_URTM.pdf')
downloaded = not os.path.exists(pdf)
if downloaded:
    print('downloading', URL); urllib.request.urlretrieve(URL, pdf)
got = hashlib.sha256(open(pdf, 'rb').read()).hexdigest()
if got != SHA256:
    if downloaded: os.remove(pdf)   # do not let the next run reuse a bad download
    sys.exit(f'SHA-256 of {pdf} is {got}, expected {SHA256}; nothing written')
import fitz  # PyMuPDF
target = os.path.join(out, 'urtm24-4.txt')
open(target, 'wb').write(fitz.open(pdf).embfile_get('urtm24-4.txt'))
sys.path.insert(0, ROOT)
import smdecoder
rules, runs = smdecoder.load_urtm(target)
assert len(rules) == 84 and len(runs) == 4, (len(rules), len(runs))
print(f'wrote {target}: {len(rules)} quintuples, {len(runs)} recorded test runs')
