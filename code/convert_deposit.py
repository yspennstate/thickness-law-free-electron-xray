"""Prepare the files deposited by Zhai et al. (DR-NTU, doi:10.21979/N9/WZAMZ0) for the scripts.

Usage: python3 convert_deposit.py DOWNLOAD_DIR WORK_DIR

DOWNLOAD_DIR holds the files of the dataset under their published names, the tables in the
tab-delimited download.  WORK_DIR receives files/ (copies under short names) and sheets.json
(the spreadsheets as lists of rows).  Keep both outside this repository: the dataset has its own
licence (CC BY-NC 4.0).
"""
import json
import os
import shutil
import sys
import zipfile, re, json
import xml.etree.ElementTree as ET
NS = {'a': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
def xlsx(p):
    z = zipfile.ZipFile(p); ss = []
    if 'xl/sharedStrings.xml' in z.namelist():
        for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('a:si', NS):
            ss.append(''.join(t.text or '' for t in si.iter('{%s}t' % NS['a'])))
    rows = []
    for r in ET.fromstring(z.read('xl/worksheets/sheet1.xml')).iter('{%s}row' % NS['a']):
        row = []
        for c in r.findall('a:c', NS):
            v = c.find('a:v', NS); t = c.get('t')
            val = None if v is None else (ss[int(v.text)] if t == 's' else v.text)
            row.append(val)
        rows.append(row)
    return rows
NAMES = {
    'Figure 3a Inset.tab': 'fig3a_inset.tab',
    'Figure 3b Experiment.tab': 'fig3b_exp.tab',
    'Figure 3b Bremsstrahlung.tab': 'fig3b_brems.tab',
    'Figure 3b Theory emission.tab': 'fig3b_emission.tab',
    'Figure 3c.xlsx': 'fig3c.xlsx',
    'Figure 3d.xlsx': 'fig3d.xlsx',
    'Figure 4a left panel.xlsx': 'fig4a_left.xlsx',
    'Figure 4a right panel.xlsx': 'fig4a_right.xlsx',
}


def main(download, work):
    files = os.path.join(work, 'files')
    os.makedirs(files, exist_ok=True)
    sheets = {}
    for name, short in NAMES.items():
        shutil.copyfile(os.path.join(download, name), os.path.join(files, short))
        if short.endswith('.xlsx'):
            sheets[short] = xlsx(os.path.join(files, short))
    with open(os.path.join(work, 'sheets.json'), 'w') as f:
        json.dump(sheets, f)
    print('wrote', len(NAMES), 'files')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
