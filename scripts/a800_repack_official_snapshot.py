"""Repack a NAS snapshot while keeping the official TrackEval files byte-recoverable."""

import argparse
import copy
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
from zipfile import ZIP_DEFLATED, ZipFile


INDEX = '_official_snapshot_file_index.json'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def official_gzip(name, data):
    output = io.BytesIO()
    with gzip.GzipFile(filename=Path(name).name, fileobj=output, mode='wb', mtime=0) as stream:
        stream.write(data)
    return output.getvalue()


def unpack_mask(data):
    with ZipFile(io.BytesIO(data)) as archive:
        assert archive.namelist() == ['bits.npy', 'size.npy']
        bits = archive.read('bits.npy')
        size = archive.read('size.npy')
    return len(bits).to_bytes(8,'little') + bits + size


def restore_mask(data):
    split = 8 + int.from_bytes(data[:8],'little')
    output = io.BytesIO()
    with ZipFile(output,'w',compression=ZIP_DEFLATED) as archive:
        for name, payload in (('bits.npy',data[8:split]),('size.npy',data[split:])):
            with archive.open(name,'w',force_zip64=True) as stream:
                stream.write(payload)
    return output.getvalue()


def add_file(archive, member, data):
    entry = copy.copy(member)
    entry.size = len(data)
    archive.addfile(entry, io.BytesIO(data))


def repack(source, destination, *, preset=3, pack_masks=False):
    entries = {}
    with tarfile.open(source, 'r:*') as original, tarfile.open(destination, 'x:xz', preset=preset) as compact:
        for member in original:
            assert member.name != INDEX and (member.isdir() or member.isfile())
            if member.isdir():
                compact.addfile(member)
                continue
            with original.extractfile(member) as stream:
                data = stream.read()
            decoded = member.name.endswith('/official_detailed.csv.gz')
            packed_mask = pack_masks and member.name.endswith('/mask.npz')
            entries[member.name] = dict(sha256=digest(data), decoded=decoded, packed_mask=packed_mask)
            if decoded:
                plain = gzip.decompress(data)
                assert official_gzip(member.name, plain) == data
                data = plain
            if packed_mask:
                plain = unpack_mask(data)
                assert restore_mask(plain) == data
                data = plain
            add_file(compact, member, data)
        add_file(compact, tarfile.TarInfo(INDEX), json.dumps(entries, sort_keys=True).encode())
    return len(entries)


def recover(source, destination=None):
    with tarfile.open(source, 'r:xz') as compact:
        with compact.extractfile(INDEX) as stream:
            entries = json.load(stream)
        restored = tarfile.open(destination, 'x:gz', compresslevel=1) if destination else None
        seen = set()
        try:
            for member in compact:
                if member.name == INDEX:
                    continue
                if member.isdir():
                    if restored:
                        restored.addfile(member)
                    continue
                assert member.name not in seen
                entry = entries[member.name]
                with compact.extractfile(member) as stream:
                    data = stream.read()
                if entry['decoded']:
                    data = official_gzip(member.name, data)
                if entry.get('packed_mask',False):
                    data = restore_mask(data)
                assert digest(data) == entry['sha256'], member.name
                if restored:
                    add_file(restored, member, data)
                seen.add(member.name)
        finally:
            if restored:
                restored.close()
        assert seen == entries.keys()
        return len(seen)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('repack', 'verify', 'recover'))
    cli.add_argument('source', type=Path)
    cli.add_argument('destination', type=Path, nargs='?')
    cli.add_argument('--preset', type=int, choices=range(10), default=3)
    cli.add_argument('--pack-masks', action='store_true')
    args = cli.parse_args()
    if args.action != 'verify' and args.destination is None:
        cli.error('destination is required')
    n = (repack(args.source, args.destination, preset=args.preset, pack_masks=args.pack_masks)
         if args.action == 'repack' else recover(args.source, args.destination))
    print(n)
