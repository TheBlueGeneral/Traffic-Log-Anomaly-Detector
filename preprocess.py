import re, pandas as pd
RE_IP = re.compile(r'\b\d{1,3}(?:\.\d{1,3}){3}\b')
RE_HEX = re.compile(r'0x[0-9a-fA-F]+')
RE_NUM = re.compile(r'\b\d+\b')
RE_PATH = re.compile(r'(/[\w./_-]+)')
def normalize_line(line: str) -> str:
    s = line.strip()
    s = RE_IP.sub('<IP>', s)
    s = RE_HEX.sub('<HEX>', s)
    s = RE_NUM.sub('<NUM>', s)
    s = RE_PATH.sub('<PATH>', s)
    s = ' '.join(s.split()).lower()
    return s

def extract_templates(lines, top_k=1000):
    norm = [normalize_line(l) for l in lines]
    from collections import Counter
    cnt = Counter(norm)
    most = cnt.most_common(top_k)
    templates = [t for t,_ in most]
    return templates, cnt

def to_dataframe(lines):
    norm = [normalize_line(l) for l in lines]
    return pd.DataFrame({'raw': lines, 'normalized': norm})
