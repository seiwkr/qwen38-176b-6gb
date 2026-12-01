import sys,os,numpy as np,torch,time
R0=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..')); os.chdir(R0); sys.path.insert(0,R0+'/research/scripts')
import sticky_router_sim as S, router_eval as R, pack_decode as P, h1b_h6_sweep as H
def get(layer,maxrow):
    recs=S.read_dump('data/xdump/x1.bin'); xs=[]
    for r in recs:
        l=r[0] if isinstance(r,(tuple,list)) else r['layer']
        if l==layer: xs.append(np.asarray(r[-1] if isinstance(r,(tuple,list)) else r['x']))
    return np.concatenate(xs).reshape(-1,2560).astype(np.float32)[:maxrow]
@torch.no_grad()
def outputs(layer,Xn,W,dec):
    X=torch.from_numpy(Xn); z=X@torch.from_numpy(W).T; tv,idx=torch.topk(z,10,-1); w=torch.softmax(tv,-1)
    gu,dn=R.layer_tensors(layer); Xd=X.cuda().half(); offs=H.precompute_expert_offsets(layer)
    N=len(X); ref=torch.zeros(N,2560); p10=torch.zeros(N,2560); p6=torch.zeros(N,2560)
    for e in range(P.NE):
        rr,jj=(idx==e).nonzero(as_tuple=True)
        if len(rr)==0: continue
        xe=Xd[rr]; gb=R.bf16_to_f32(gu[e].reshape(-1)).view(1280,2560).cuda().half(); db=R.bf16_to_f32(dn[e].reshape(-1)).view(2560,640).cuda().half()
        h=xe@gb.T; yb=((torch.nn.functional.silu(h[:,:640])*h[:,640:])@db.T).float().cpu()
        g,u,d=dec.decode_expert(layer,e,offs[e]); yp=((torch.nn.functional.silu(xe@g.T)*(xe@u.T))@d.T).float().cpu()
        ww=w[rr,jj][:,None]; ref.index_add_(0,rr,ww*yb); p10.index_add_(0,rr,ww*yp); k=jj<6; p6.index_add_(0,rr[k],(ww*yp)[k])
    return X,ref,p10,p6
def ev(Y,Yh): return float(((Y-Yh)**2).sum()/(Y**2).sum())
if __name__=='__main__':
    Ws=S.router_weights(); dec=H.GpuPackDecoder()
    for layer in map(int,sys.argv[1].split(',')):
        t=time.time(); Xn=get(layer,int(sys.argv[2])); W=Ws[layer]; W=np.asarray(W,dtype=np.float32)
        X,ref,p10,p6=outputs(layer,Xn,W,dec); N=len(X); n=int(N*.8)
        for name,y in (('k10',p10),('k6',p6)):
            r=ref-y; tr,te=slice(0,n),slice(n,N); base=ev(ref[te],y[te])
            m=r[tr].mean(0); b=ev(ref[te],y[te]+m)
            g=float((ref[tr]*y[tr]).sum()/(y[tr]**2).sum()); gs=ev(ref[te],g*y[te])
            Xt=X[tr].cuda(); mu=Xt.mean(0); sd=Xt.std(0)+1e-6; A=(Xt-mu)/sd; K=A@A.T/2560; T=(r[tr]-m).cuda(); Ate=((X[te].cuda()-mu)/sd)@A.T/2560
            best=(9,0,0)
            for lam in (.03,.1,.3,1,3,10):
                pr=Ate@torch.linalg.solve(K+lam*torch.eye(n,device='cuda'),T)
                for a in (1.,):
                    e=ev(ref[te],y[te]+m+pr.cpu()); best=min(best,(e,lam,0))
            print(f'L{layer} N{N} {name}: base {base:.4f} | bias {b:.4f} | gain {g:.3f}->{gs:.4f} | ridge {best[0]:.4f} (lam {best[1]}) {time.time()-t:.0f}s',flush=True)
