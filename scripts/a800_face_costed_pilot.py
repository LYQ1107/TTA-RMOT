"""Registered cost-matched fixation test with a separate generation and evaluation process."""
import argparse

from flex_tta.runtime.pf_receipts import atomic_json
from flex_uda.active.costed_fixation import CostedFixation
from scripts.a800_face_contrast_pilot import CASES, OUT as PREVIOUS, PUBLIC, generate, evaluate

OUT = PREVIOUS.parent/'face_strict_prefix_costed3_20261130'

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['generate','evaluate'])
    if p.parse_args().phase=='generate':
        generate(OUT,CostedFixation)
    else:
        evaluate(OUT,'face_strict_prefix_costed3_20261130.json')
        from scripts.a800_face_contrast_postseal import run
        atomic_json(PUBLIC/'face_costed_pairs_truth_20261130.json',run(OUT,CASES))
