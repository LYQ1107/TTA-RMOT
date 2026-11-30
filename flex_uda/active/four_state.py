"""A joint visual observation for two physical candidates, permitting zero or two targets."""
from PIL import Image,ImageDraw,ImageFont,ImageOps
import numpy as np
from scipy.special import softmax

FONT=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',16)
MEMBERS=np.array([[False,False],[True,False],[False,True],[True,True]])


def panel(full,boxes,crops):
    canvas=Image.new('RGB',(640,660),(70,70,70))
    overview=ImageOps.contain(full,(640,320))
    x0=(640-overview.width)//2;y0=(320-overview.height)//2
    canvas.paste(overview,(x0,y0));draw=ImageDraw.Draw(canvas)
    for j,(bbox,crop) in enumerate(zip(boxes,crops,strict=True)):
        x,y,w,h=bbox;sx=overview.width/full.width;sy=overview.height/full.height
        xa=max(x0,min(639,x0+x*sx));ya=max(y0,min(319,y0+y*sy))
        xb=max(xa,min(639,x0+(x+w)*sx));yb=max(ya,min(319,y0+(y+h)*sy))
        label=('1','2')[j];draw.rectangle((xa,ya,xb,yb),outline='yellow',width=2)
        draw.text((xa,ya),label,fill='black',stroke_width=2,stroke_fill='white',font=FONT)
        canvas.paste(crop,(j*320,340))
        draw.text((j*320+4,319),('1  LEFT PANEL','2  RIGHT PANEL')[j],font=FONT,fill='white')
    return canvas


def question(text):
    return ('The upper image shows the original scene. Box 1 is enlarged in the bottom LEFT panel; box 2 is enlarged in the bottom RIGHT panel. '
            'Left and right in the description refer to the original scene. Which of the two tracked candidates satisfy the entire description: "'
            +text+'"?\nA. Neither candidate\nB. Only candidate 1\nC. Only candidate 2\nD. Both candidates\nAnswer with one letter.')


def probabilities(logits):
    return softmax(np.asarray(logits,dtype=float)[...,:4],axis=-1)


def marginals(p):
    return np.asarray(p)@MEMBERS.astype(float)


def restore(p):
    return np.asarray(p)[...,[0,2,1,3]]


def conditional(p,primary):
    a,b,c,d=np.asarray(p,dtype=float)
    return (1-primary)*c/max(a+c,1e-300)+primary*d/max(b+d,1e-300)


def contract():
    p=probabilities([0.,2.,-2.,3.])
    np.testing.assert_allclose(marginals(restore(p)),marginals(p)[::-1])
    np.testing.assert_allclose(conditional(p,marginals(p)[0]),marginals(p)[1])
    for x in (0.,.5,1.):assert abs(conditional([.5,0,0,.5],x)-x)<1e-12

