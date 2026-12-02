"""Two-candidate binary readouts from the same frozen language-decoder pass."""
import numpy as np


MODES = ('FINAL','EARLY','LATE_CONTRAST','CENTER_BLEND','CENTER_SWAP','CENTER_LATE')


def readouts(final, layers):
    """Candidate centering changes a pair's spread while preserving its mean logit."""
    final = np.asarray(final,dtype=float)
    early = np.asarray(layers,dtype=float).mean(0)

    def contrast(values):
        spread = values[0]-values[1]
        shift = .25*np.clip(spread-(final[0]-final[1]),-4.,4.)
        return final + np.array([shift,-shift])

    return dict(zip(MODES,(final,early,final+np.clip(final-early,-2.,2.),
                           contrast(early),contrast(early[::-1]),
                           contrast(2*final-early)),strict=True))


def contract():
    final = np.array([1.,2.])
    early = np.array([[3.,0.],[3.,0.]])
    x = readouts(final,early)
    for mode in ('CENTER_BLEND','CENTER_SWAP','CENTER_LATE'):
        assert x[mode].sum()==final.sum()
        np.testing.assert_array_equal(readouts(final[::-1],early[:,::-1])[mode],x[mode][::-1])
    np.testing.assert_array_equal(x['FINAL'],final)
    np.testing.assert_array_equal(x['CENTER_BLEND'],[2.,1.])
    np.testing.assert_array_equal(x['CENTER_SWAP'],[.5,2.5])
    np.testing.assert_array_equal(x['CENTER_LATE'],[0.,3.])
    for m,s in readouts([0.,0.],[[0.,0.]]).items():
        assert np.array_equal(s,[0.,0.]),m
