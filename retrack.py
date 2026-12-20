"""Repeat pose extraction with an upright crop on the occluded UCF clip.
Usage: python retrack.py path/to/v_Lunges_g13_c01.avi
The crop tracks the subject, not individual joints. Keep original frame IDs.
"""
from pathlib import Path
import cv2,numpy as np,sys
import mediapipe as mp
from mediapipe.framework import calculator_pb2
from mediapipe.framework.formats.rect_pb2 import NormalizedRect
from mediapipe.python.solution_base import SolutionBase

ROOT=Path(__file__).resolve().parent
KEY='v_Lunges_g13_c01'
# Frame, horizontal centre, vertical centre and square size in source pixels.
boxes=np.array([(0,160,135,245),(20,160,135,245),(40,160,131,227),(60,166,151,212),
                (80,167,152,209),(100,166,129,198),(120,166,118,190),(140,168,134,175),
                (160,170,143,174),(180,171,118,168),(200,174,106,155),(220,175,113,151),
                (240,177,126,145),(266,175,100,142)])

def extract(path,dest):
    g=calculator_pb2.CalculatorGraphConfig()
    g.ParseFromString((Path(mp.__file__).parent/'modules/pose_landmark/pose_landmark_cpu.binarypb').read_bytes())
    keep=[n for n in g.node if n.calculator in ('ImagePropertiesCalculator','PoseLandmarkByRoiCpu','PoseLandmarkFiltering')]
    del g.node[:]
    g.node.extend(keep)
    g.input_stream[:]=['IMAGE:image','ROI:pose_rect']
    g.output_stream[:]=['WORLD_LANDMARKS:pose_world_landmarks']
    g.input_side_packet[:]=['SMOOTH_LANDMARKS:smooth_landmarks','ENABLE_SEGMENTATION:enable_segmentation','MODEL_COMPLEXITY:model_complexity']
    cap=cv2.VideoCapture(str(path))
    rows=[]
    with SolutionBase(graph_config=g,side_inputs={'model_complexity':2,'smooth_landmarks':True,'enable_segmentation':False}) as model:
        for f in range(267):
            ok,img=cap.read()
            assert ok and img.shape[:2]==(240,320)
            x,y,s=[np.interp(f,boxes[:,0],column) for column in boxes.T[1:]]
            roi=NormalizedRect(x_center=x/320,y_center=y/240,width=s/320,height=s/240,rotation=0)
            result=model.process({'image':cv2.cvtColor(img,cv2.COLOR_BGR2RGB),'pose_rect':roi})
            if result.pose_world_landmarks:
                rows.append([(f,j,lm.x,-lm.y,lm.z,lm.visibility) for j,lm in enumerate(result.pose_world_landmarks.landmark)])
    cap.release()
    a=np.array(rows)
    print('frames',len(a),'gaps',np.where(np.diff(a[:,0,0])!=1),'nose-hip',np.round((a[:,0,3]-a[:,24,3])[::6],2))
    np.savez_compressed(dest,data=a.reshape(-1,6))
if __name__=='__main__':
    extract(sys.argv[1],ROOT/'retracked.npz')
