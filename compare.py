"""Side-by-side replay with a shared view, scale and time for each excerpt."""
from demo import cv2, np, ff, text, pose, project, navy, muted, mint, ink, root
from stabilize import METHODS, load, VISIBLE

examples = [
    ('t1',249,304,np.pi/2,'Squat   /   Wrist depth'),
    ('v_Lunges_g11_c01',112,175,0.,'Lunge   /   Left and right legs'),
    ('t2',42,101,0.,'Push-up   /   Hands and elbows'),
    ('t3',175,234,0.,'Lunge   /   Step and return'),
    ('v_Lunges_g13_c01',10,69,0.,'Lunge   /   Head occlusion'),
]
def render():
    writer=ff.write_frames('PoseComparison.mp4',(1280,672),fps=12,codec='libx264',
                           pix_fmt_in='bgr24',quality=None,output_params=['-crf','17','-movflags','+faststart'])
    writer.send(None)
    try:
        for number,(key,start,end,angle,chapter) in enumerate(examples,1):
            takes=[]
            for method in METHODS:
                a=load(root/'poses'/(key+'.npz'),method)
                take=a[(a[:,0,0]>=start)&(a[:,0,0]<=end)]
                assert np.array_equal(take[:,0,0],np.arange(start,end+1))
                takes.append(take[:,:,2:5])
            xy=project(np.vstack(takes),angle,300).reshape(4,len(take),33,2)
            travel=np.linalg.norm(np.diff(np.stack(takes)[:,:,VISIBLE],axis=1),axis=3).max(2)*100
            for i in range(len(take)):
                canvas=np.full((672,1280,3),navy,np.uint8)
                text(canvas,f'{number:02}  /  05     '+chapter,(29,48),.78,ink,2)
                text(canvas,f'{key}     Frame {start+i:03}',(807,46),.60,muted)
                for j,label in enumerate(['BlazePose','Mean  /  5','Median  /  3','Median  +  repair']):
                    x=j*316+16
                    canvas[76:613,x:x+300]=(60,45,31) if j<3 else (61,61,24)
                    text(canvas,label,(x+21,114),.73,mint if j==3 else ink,2)
                    pose(canvas,xy[j,i],x+150,300)
                    text(canvas,'Max step    '+(f'{travel[j,i-1]:4.1f} cm' if i else '--'),(x+37,589),.59,muted)
                text(canvas,'Left',(30,652),.57,mint)
                text(canvas,'Right',(111,652),.57,(239,171,98))
                text(canvas,'Largest 3D displacement across 17 landmarks    /    12 frames per second',(310,652),.58,muted)
                writer.send(canvas)
    finally:
        writer.close()

if __name__=='__main__':
    render()
