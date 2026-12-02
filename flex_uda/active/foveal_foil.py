"""Controlled predicate alternatives and current-or-past evidence panels."""
import re

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.special import softmax


PARTS = {
    'upper': r'(?:shirt|tshirt|t-shirt|top|coat|hoodie|jacket|jersey)',
    'lower': r'(?:pants|trousers|skirt|shorts|jeans)',
}
COLORS = {
    'black':'white','white':'black','red':'blue','blue':'red','green':'yellow','yellow':'green',
    'purple':'pink','pink':'purple','gray':'brown','grey':'brown','brown':'gray',
    'silver':'black','light':'dark','dark':'light',
}
COLOR = r'\b(' + '|'.join(COLORS) + r')\b'
MOTION = {'in motion':'at rest','at rest':'in motion','moving':'stationary',
          'stationary':'moving','parked':'moving'}
SIDES = {'left':'right','right':'left'}
CONTEXT = ('Image 1 is the current whole scene with the target outlined in red. '
           '{trail}{panel}')
PANEL_HINT = {
    'plain':'Image 2 shows a close-up of that target. ',
    'appearance':'Image 2 shows the close-up above and an enlarged area from the same current scene below. ',
    'motion':'Image 2 shows the current close-up above and the same image area at two times below. '
             'The bottom left is earlier and bottom right is current. The red box indicates the target at each time. ',
}


def foil(text):
    def edited(match, table, family):
        word = match.group(1)
        new = table[word.lower()]
        if word.isupper():
            new = new.upper()
        elif word[0].isupper():
            new = new.capitalize()
        return family,text[:match.start(1)]+new+text[match.end(1):],word

    for group,part in PARTS.items():
        hit = re.search(COLOR+r'\s+'+part+r'\b',text,re.IGNORECASE)
        if hit:
            return edited(hit,COLORS,group)
    hit = re.search(r'\b('+'|'.join(MOTION)+r')\b',text,re.IGNORECASE)
    if hit:
        return edited(hit,MOTION,'motion')
    hit = re.search(r'\b(left|right)(?=(?:[-\s]+(?:side|hand|team)|\s*(?:[.,]|$)))',text,re.IGNORECASE)
    if hit:
        return edited(hit,SIDES,'side')
    hit = re.search(COLOR,text,re.IGNORECASE)
    return edited(hit,COLORS,'body') if hit else None


def panel(overview,detail):
    """Same raster and image token grid as the original 320-pixel crop."""
    base=Image.new('RGB',(320,320),(123,123,123))
    a=ImageOps.contain(overview,(320,128),Image.Resampling.BICUBIC)
    base.paste(a,((320-a.width)//2,(128-a.height)//2))
    base.paste(detail.resize((320,190),Image.Resampling.BICUBIC),(0,130))
    return base


def current_detail(im,box,family,attribute,wrong):
    x,y,x1,y1=box
    w,h=x1-x,y1-y
    if family in ('upper','lower','body'):
        if wrong:
            family={'upper':'lower','lower':'upper','body':'lower'}[family]
        a,b={'upper':(.04,.60),'lower':(.44,1.),'body':(.06,.94)}[family]
        bounds=(x+.04*w,y+a*h,x1-.04*w,y+b*h)
    elif (attribute.lower()=='left')!=wrong:
        bounds=(x-.9*w,y-.14*h,x1+.10*w,y1+.14*h)
    else:
        bounds=(x-.10*w,y-.14*h,x1+.9*w,y1+.14*h)
    return crop(im,bounds)


def crop(im,b):
    x,y,u,v = (round(t) for t in b)
    x,y,u,v = max(0,x),max(0,y),min(im.width,u),min(im.height,v)
    assert x<u and y<v
    return im.crop((x,y,u,v))


def motion_detail(current,previous,box,past_box,wrong):
    boxes=np.asarray([past_box,box])
    origin=boxes[:,:2].min(0)
    end=boxes[:,2:].max(0)
    lo=np.maximum(0,np.floor(origin-.25*(end-origin))).astype(int)
    hi=np.minimum(current.size,np.ceil(end+.25*(end-origin))).astype(int)
    size=hi-lo
    assert np.all(size>0)
    dest=Image.new('RGB',(320,190),(125,125,125))
    for i,(im,b) in enumerate(((current,box) if wrong else (previous,past_box),(current,box))):
        tile=crop(im,(*lo,*hi)).resize((158,190),Image.Resampling.BICUBIC)
        rect=(np.asarray(b)-np.tile(lo,2))*np.tile(np.array([158,190])/size,2)
        ImageDraw.Draw(tile).rectangle(rect.tolist(),outline=(255,40,40),width=2)
        dest.paste(tile,(i*162,0))
    return dest


def score(logits,original_first):
    p = softmax(np.asarray(logits,dtype=float))
    index = 0 if original_first else 1
    return float(p[index]+p[2]+.5*p[4]),p.tolist()


def contract():
    assert foil('A dancer with white shirt and black pants')==(
       'upper','A dancer with black shirt and black pants','white')
    assert foil('autos that are in motion')==('motion','autos that are at rest','in motion')
    assert foil('the libero on the left-side team')==('side','the libero on the right-side team','left')
    assert foil('the individuals left behind') is None
    a,b=score([8.,0.,0.,0.,0.],True)[0],score([0.,8.,0.,0.,0.],False)[0]
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-15)
    assert .49 < score([0.,0.,0.,0.,10.],True)[0] < .51
    im=Image.new('RGB',(100,100),'gray')
    ImageDraw.Draw(im).rectangle((10,10,90,48),fill='red')
    ImageDraw.Draw(im).rectangle((10,51,90,90),fill='blue')
    foc=current_detail(im,(10,10,90,90),'upper','red',False)
    wrong=current_detail(im,(10,10,90,90),'upper','red',True)
    assert np.asarray(foc)[:,:,0].mean()>np.asarray(wrong)[:,:,0].mean()
    prior=Image.new('RGB',(100,100),'black')
    true=motion_detail(im,prior,(10,10,90,90),(12,12,92,91),False)
    sham=motion_detail(im,prior,(10,10,90,90),(12,12,92,91),True)
    np.testing.assert_array_equal(np.asarray(true)[:,162:],np.asarray(sham)[:,162:])
    assert not np.array_equal(np.asarray(true)[:,:158],np.asarray(sham)[:,:158])
    assert panel(im,foc).size==panel(im,true).size==(320,320)
