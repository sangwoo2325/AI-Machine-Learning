"""Recreate the demo from keypoints and study.py per-window predictions."""
from pathlib import Path
import csv
import sys
import cv2
import numpy as np
import imageio_ffmpeg as ff
from stabilize import VISIBLE,load

root=Path(__file__).resolve().parent
out=root/'results'
labels=['lunge','pushup','squat']
edges=[(11,12),(11,23),(12,24),(23,24),(11,13),(13,15),(12,14),(14,16),
       (23,25),(24,26),(25,27),(26,28),(27,31),(28,32),(27,29),(28,30),(29,31),(30,32)]
ink=(244,245,245)
muted=(190,174,152)
mint=(172,225,66)
orange=(83,141,255)
navy=(42,30,19)

def text(img,word,pos,scale,color=ink,width=1):
    cv2.putText(img,word,pos,cv2.FONT_HERSHEY_DUPLEX,scale,color,width,cv2.LINE_AA)

def project(seq,angle,width):
    # Keep a fixed scale for the recording and use the lowest contact as a floor.
    x=seq[:,:,0]*np.cos(angle)+seq[:,:,2]*np.sin(angle)
    y=seq[:,:,1]
    bottom=y[:,[15,16,27,28,29,30,31,32]].min(1)
    height=y-bottom[:,None]
    left,right=x[:,VISIBLE].min(),x[:,VISIBLE].max()
    scale=min((width-36)/(right-left),405/height[:,VISIBLE].max(),250)
    px=(x-(left+right)/2)*scale
    py=545-height*scale
    return np.round(np.stack([px,py],axis=-1)).astype(np.int32)

def pose(img,coords,center,width):
    pts=coords+[center,0]
    cv2.line(img,(center-width//2+12,548),(center+width//2-12,548),(103,89,65),2,cv2.LINE_AA)
    for a,b in edges:
        color=ink if (a,b) in [(11,12),(23,24)] else mint if a%2 else (239,171,98)
        cv2.line(img,pts[a],pts[b],color,5,cv2.LINE_AA)
    neck=(pts[11]+pts[12])//2
    cv2.line(img,neck,pts[0],ink,4,cv2.LINE_AA)
    cv2.circle(img,pts[0],13,ink,-1,cv2.LINE_AA)
    for j in [11,12,13,14,15,16,23,24,25,26,27,28]:
        cv2.circle(img,pts[j],6,ink,-1,cv2.LINE_AA)

def scores(img,mode,row,y):
    prob=[float(row[k]) for k in labels]
    pred=int(np.argmax(prob))
    ok=pred==int(row['truth'])
    color=mint if ok else orange
    text(img,mode,(786,y),.59,muted)
    text(img,labels[pred].upper(),(786,y+53),1.22,color,2)
    text(img,f'{prob[pred]:.1%}',(1070,y+51),.84,color,2)
    cv2.rectangle(img,(788,y+75),(1203,y+82),(90,74,52),-1)
    cv2.rectangle(img,(788,y+75),(788+round(415*prob[pred]),y+82),color,-1)
    text(img,"Correct" if ok else "Misclassified",(786,y+119),.6,color)

def render(raw=None):
    meta=list(csv.DictReader((root/'manifest.csv').open()))
    chosen='stable_geometry_stance'
    records=list(csv.DictReader((out/'filtered_windows.csv').open()))
    writer=ff.write_frames('ActionDemo_v2.mp4',(1280,720),fps=30,codec='libx264',pix_fmt_in='bgr24',
                           output_params=['-crf','19','-movflags','+faststart'],quality=None)
    writer.send(None)
    try:
        for item in meta:
            if item['split']=='train':
                continue
            key=item['id']
            local=item['split']=='self'
            data=load(root/'corrected'/(key+'.npz'),'raw')
            frame_ids=data[:,0,0]
            seq=data[:,:,2:5]
            rows=[[r for r in records if r['mode']==m and r['id']==key] for m in [chosen,'stable_base']]
            starts=np.array([int(r['start']) for r in rows[0]])
            fps=float(item['fps'])
            movie=None
            if local and raw:
                cap=cv2.VideoCapture(str(Path(raw)/(key+'.mp4')))
                movie=[]
                while True:
                    ok,img=cap.read()
                    if not ok:
                        break
                    movie.append(cv2.resize(cv2.rotate(img,0),(306,544)))
                cap.release()
                assert len(movie)==int(item['frames'])
            front=project(seq,0,316)
            side=project(seq,0 if movie is not None else np.pi/2,355)
            count=round((starts[-1]+30-starts[0])*30/fps)
            for f in range(count):
                index=starts[0]+int(f*fps/30)
                j=np.argmin(abs(frame_ids-index))
                w=np.argmin(abs(starts+14.5-index))
                if not starts[w] <= index < starts[w]+30:
                    continue
                canvas=np.full((720,1280,3),navy,np.uint8)
                canvas[90:636,32:732]=(60,45,31)
                text(canvas,"ACTION  /  03",(34,56),.88,mint,2)
                text(canvas,("Personal test" if local else "UCF101  /  YouTube")+"    "+key,(310,54),.66)
                if movie is not None:
                    canvas[91:635,33:339]=movie[index]
                else:
                    pose(canvas,front[j],193,316)
                    text(canvas,"XY",(55,605),.5,muted)
                pose(canvas,side[j],542,355)
                text(canvas,"XY" if movie is not None else "ZY",(680,605),.5,muted)
                text(canvas,"Left",(394,605),.53,mint)
                text(canvas,"Right",(462,605),.53,(239,171,98))
                text(canvas,"TRUE ACTION",(786,134),.58,muted)
                text(canvas,item['label'].upper(),(786,190),1.33,ink,2)
                scores(canvas,"Joint angles + ankle gap",rows[0][w],265)
                scores(canvas,"Full coordinates MLP",rows[1][w],465)
                text(canvas,f"Frame {index:03}      Window {starts[w]:03} - {starts[w]+29:03}",(35,684),.62)
                text(canvas,"Offline predictions   /   softmax",(786,684),.6,muted)
                if key=='v_Lunges_g13_c01':
                    text(canvas,"New ROI",(285,605),.5,muted)
                canvas[712:720,:round((f+1)/count*1280)]=mint
                writer.send(canvas)
    finally:
        writer.close()

if __name__=='__main__':
    render(sys.argv[1] if len(sys.argv)>1 else None)
