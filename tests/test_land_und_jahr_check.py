import os
import json
from typing import List, Dict

# Ensure package import from repo root
import sys
sys.path.insert(0, os.path.abspath(os.path.dirname(os.path.dirname(__file__))))

from movie_metadata.metadata import extract_txt_meta_year_and_countries as _extract_txt_meta_year_and_countries

ROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'Test', 'Land und Jahr')


def scan_folder(folder: str) -> Dict[str, Dict]:
    results = {}
    for entry in sorted(os.listdir(folder)):
        if not entry.lower().endswith('.txt'):
            continue
        path = os.path.join(folder, entry)
        try:
            with open(path, 'r', encoding='utf-8', errors='replace') as f:
                lines = [ln.rstrip('\n') for ln in f]
        except Exception as e:
            results[entry] = {'error': str(e)}
            continue
        year, countries, keys, info_line, desc_line = _extract_txt_meta_year_and_countries(lines)
        results[entry] = {
            'year': year,
            'countries': countries,
            'country_keys': list(keys) if isinstance(keys, set) else keys,
            'info_line': info_line,
            'description_meta_line': desc_line,
        }
    return results


def main():
    if not os.path.isdir(ROOT):
        print('Folder not found:', ROOT)
        return 2
    res = scan_folder(ROOT)
    ok = [f for f, r in res.items() if r.get('year')]
    nok = [f for f, r in res.items() if not r.get('year')]
    print(f'Total files: {len(res)}')
    print(f'With year: {len(ok)}')
    print(f'Without year: {len(nok)}')
    if nok:
        print('\nFiles without detected year:')
        for f in nok:
            print(' -', f)
    out_path = os.path.join(os.path.dirname(__file__), 'land_und_jahr_results.json')
    with open(out_path, 'w', encoding='utf-8') as out:
        json.dump(res, out, ensure_ascii=False, indent=2)
    print('\nWrote results to', out_path)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
