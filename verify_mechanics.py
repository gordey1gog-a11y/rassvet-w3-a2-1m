"""Check actual opening times, funding sign, next-bar trailing and double-touch handling."""
import numpy as np
from execution import replay
from packing_common import donor
def run():
    base=1704067200000
    t=base+np.arange(30,dtype=np.int64)*60000+59999
    op=np.full(len(t),100.);high=op+.1;low=op-.1;cl=op.copy()
    signal=np.zeros(len(t),np.int8);signal[0]=1
    flow=np.zeros(len(t));thesis=np.full(len(t),np.nan);gaps=np.zeros(len(t),np.int64)
    settle=base+2*60000
    rt=settle+np.arange(-1,2,dtype=np.int64)*28800000
    rates=np.array([0.,.001,0.]);marks=np.full(3,100.);epochs=np.zeros(3,np.int64);hours=np.full(3,8.)
    def calc(mode,a,b):
        return replay(signal,np.array([0]),op,high,low,cl,t,flow,thesis,mode,a,b,rt,rates,marks,gaps,epochs,hours)[0]
    row=calc(0,1,0)
    assert row[0]==2 and row[8]==settle and np.isclose(row[2],0) and np.isclose(row[3],10) and np.isclose(row[4],-26)
    marks[1]=np.nan;row=calc(0,1,0);assert np.isnan(row[4]) and np.isfinite(row[2]);marks[1]=100.
    high[1]=100.4;op[2]=100.2;low[2]=100.1;high[2]=100.3
    row=calc(4,30,100);assert row[0]==2 and row[7]==5 and np.isclose(row[2],20) and np.isclose(row[4],-6)
    low[1]=99.6;row=calc(5,30,30)
    assert row[0]==1 and row[7]==9 and np.isclose(row[2],-30) and np.isclose(row[4],-46)
    signal[0]=-1;row=calc(0,1,0);assert np.isclose(row[3],-10) and np.isclose(row[4],-26)
    grid=base+np.arange(3*1440,dtype=np.int64)*60000+59999
    j=donor(grid,np.array([7,1447,2887]),base,base+3*86400000,1)
    assert j.tolist()==[1447,2887,7]
    print("verified exact funding mechanics, unknown settlement exclusion, next-bar stop, bracket and whole-day wrap")
if __name__=="__main__":run()
