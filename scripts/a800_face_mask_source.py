"""Run the same fresh source exporter, optionally binding the broadcast decoder."""
from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

from scripts import a800_face_raw_source as raw


def export(direction,video,out,optimize):
    from face_mask_broadcast import broadcast_decode
    from flex_uda.presence import graph_language_decode

    Original=graph_language_decode.GraphLanguageDecode

    @contextmanager
    def bound(model,**options):
        # Install after FrozenLanguageDecode has inspected the vendor method
        # and patched the irrelevant training regularizer.
        with Original(model,**options) as context, broadcast_decode(model):
            yield context

    with ExitStack() as s:
        if optimize:
            s.enter_context(patch.object(graph_language_decode,'GraphLanguageDecode',bound))
        raw.extract(direction,video,out,packed_transfer=True,profile=True,reuse_language=True,
                    graph_decode=True,graph_visual=True)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('direction')
    p.add_argument('video')
    p.add_argument('out',type=Path)
    p.add_argument('mode',choices=('BROADCAST','BASE'))
    a=p.parse_args()
    export(a.direction,a.video,a.out,a.mode=='BROADCAST')
