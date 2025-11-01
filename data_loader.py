import os, requests, numpy as np, random, gzip, shutil
from pathlib import Path
from tqdm import tqdm

ZENODO_HDFS_NPZ = "https://zenodo.org/record/3227177/files/HDFS.npz?download=1"

def download_file(url, dst, timeout=60):
    try:
        print(f"Downloading {url} -> {dst}")
        r = requests.get(url, stream=True, timeout=timeout)
        r.raise_for_status()
        with open(dst, 'wb') as f:
            for chunk in r.iter_content(8192):
                if chunk:
                    f.write(chunk)
        return True
    except Exception as e:
        print('Download failed:', e)
        return False

def load_hdfs_npz(dst_dir='data'):
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, 'HDFS.npz')
    ok = download_file(ZENODO_HDFS_NPZ, dst)
    if not ok:
        print('Falling back to synthetic logs')
        return generate_synthetic_logs(dst_dir, n=20000)
    try:
        data = np.load(dst, allow_pickle=True)
        # try common keys; adapt if Zenodo format differs
        if 'structured_log' in data:
            logs = data['structured_log'].tolist()
        elif 'X' in data:
            logs = ['log_entry_%d' % i for i in range(data['X'].shape[0])]
        else:
            logs = []
        print('Loaded', len(logs), 'rows from npz')
        return logs
    except Exception as e:
        print('Failed to read npz:', e)
        return generate_synthetic_logs(dst_dir, n=20000)

def generate_synthetic_logs(dst_dir='data', n=10000):
    os.makedirs(dst_dir, exist_ok=True)
    levels = ['INFO','WARN','ERROR','DEBUG']
    services = ['auth','hdfs','namenode','datanode','rpc','scheduler']
    msgs = [
        'Client connected from {ip} for {service}',
        'Block report for block {hex} received',
        'Failed to commit transaction {txid}: disk full',
        'File {path} not found: returning 404',
        'Heartbeat received from datanode {nodeid}',
        'User {user} authenticated successfully',
        'Permission denied for user {user} on file {path}'
    ]
    logs = []
    for i in range(n):
        lvl = random.choices(levels, weights=[0.6,0.2,0.1,0.1])[0]
        svc = random.choice(services)
        template = random.choice(msgs)
        log = f"{lvl} {svc} " + template.format(
            ip=f"192.168.{random.randint(0,255)}.{random.randint(0,255)}",
            hex=hex(random.getrandbits(32))[2:],
            txid=random.randint(1000,999999),
            path=f"/user/data/file{random.randint(1,1000)}.dat",
            nodeid=f"node-{random.randint(1,50)}",
            user=f"user{random.randint(1,200)}")
        if random.random() < 0.01:
            log = 'CRITICAL kernel panic: oops - system halted'
        logs.append(log)
    out = os.path.join(dst_dir, 'synthetic_logs.txt')
    with open(out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(logs))
    print('Synthetic logs written to', out)
    return logs

if __name__ == '__main__':
    logs = load_hdfs_npz('data')
    print('Example logs:', logs[:5])
