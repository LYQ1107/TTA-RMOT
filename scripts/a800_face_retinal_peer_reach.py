"""Use the fixed-address oracle diagnostic on sealed peripheral peer answers."""

from argparse import ArgumentParser

from scripts import a800_face_packed_clock_reach as reach
from scripts import a800_face_retinal_peer as peer

if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('stage',choices=('prepare','oracle','evaluate'))
    args=cli.parse_args()
    peer.install()
    reach.NAME=peer.NAME+'_REACH'
    reach.ROOT=peer.OUT/'reach'
    reach.PROTOCOL=peer.PUBLIC/(reach.NAME+'_PROTOCOL.md')
    getattr(reach,args.stage)()
