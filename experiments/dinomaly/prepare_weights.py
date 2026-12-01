"""Verify a persistent encoder cache before allocating time to GPU training."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import shutil
import time
import urllib.request

FILENAME = 'dinov2_vitb14_reg4_pretrain.pth'
SHA256 = '73182a088cf94833c94b1666d1c99e02fe87e2007bff57b564fb6206e25dba71'
URL = 'https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/' + FILENAME


def valid(path):
    if not path.is_file():
        return False
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == SHA256


def prepare(upstream):
    target = upstream / 'backbones/weights' / FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    if valid(target):
        print('ENCODER_CACHE_VERIFIED ' + SHA256, flush=True)
        return target
    partial = target.with_suffix('.download')
    # Curl handles transient TLS/network failures; never disable certificate checking.
    if shutil.which('curl'):
        subprocess.run(['curl', '--fail', '--location', '--http1.1', '--retry', '6',
                    '--retry-all-errors', '--retry-delay', '5', '--connect-timeout', '20',
                    '--max-time', '600', '--output', str(partial), URL], check=True)
    else:
        for attempt in range(6):
            try:
                with urllib.request.urlopen(URL, timeout=60) as response, partial.open('wb') as stream:
                    shutil.copyfileobj(response, stream, length=1024*1024)
                break
            except (OSError, TimeoutError):
                if attempt == 5:
                    raise
                time.sleep(5)
    if not valid(partial):
        raise RuntimeError('Encoder checksum mismatch; incomplete download is not a usable cache')
    os.replace(partial, target)
    print('ENCODER_CACHE_VERIFIED ' + SHA256, flush=True)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream', type=Path, required=True)
    prepare(parser.parse_args().upstream)
