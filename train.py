import torch, numpy as np, csv, sys, json
from pathlib import Path
from torch import nn
from sklearn.metrics import f1_score, confusion_matrix

torch.set_num_threads(1)
labels = ["arms", "split", "jump"]
num_classes = len(labels)  # 3: arms, split, jump
rows = list(csv.DictReader(open("clips.csv")))


def features(row):
    z = np.load("poses/" + row["source"] + ".npz")
    t = z["t"]
    a = z["d"]
    idx = (t >= float(row["start"])) & (t < float(row["end"]))
    v = idx & np.isfinite(a[:, 0, 0])
    x = a[v, :, :3].astype(float)
    p = a[v, :, 4:6]
    t = t[v]
    assert len(x) > 2
    g = np.linspace(t.min(), t.max(), 30)

    def sample(y):
        return np.stack([np.interp(g, t, s) for s in y.reshape(len(y), -1).T], 1)

    x[:, :, 1] *= -1
    raw = sample(x)
    width = np.linalg.norm(x[:, 11] - x[:, 12], axis=1)
    norm = (x - x[:, [23, 24]].mean(1, keepdims=True)) / np.median(width)
    hip = p[:, [23, 24], 1].mean(1)
    extra = np.stack(
        [
            np.linalg.norm(norm[:, 15] - norm[:, 16], axis=1),
            np.linalg.norm(norm[:, 27] - norm[:, 28], axis=1),
            10 * (hip[0] - hip),
        ],
        1,
    )
    l = x[:, 27] - x[:, 23]
    r = x[:, 28] - x[:, 24]
    angle = np.arccos(
        np.clip(
            (l * r).sum(1) / np.linalg.norm(l, axis=1) / np.linalg.norm(r, axis=1),
            -1,
            1,
        )
    )
    reduced = extra.copy()
    reduced[:, 1] = angle
    return [
        raw,
        sample(norm),
        sample(np.concatenate([norm.reshape(len(x), -1), extra], axis=1)),
        sample(extra),
        sample(reduced),
    ], [
        int(idx.sum()),
        len(x),
        float(np.median(width)),
        float(np.ptp(hip)),
        float(np.median(extra[:, 0])),
        float(np.median(extra[:, 1])),
    ]


def build(dim):
    torch.manual_seed(42)
    return nn.Sequential(nn.Flatten(), nn.Linear(dim,128), nn.ReLU(),
                         nn.Linear(128,64), nn.ReLU(), nn.Linear(64,num_classes))

def scores(y,p):
    pred=p.argmax(1)
    return dict(accuracy=float((pred==y).mean()),
        macro_f1=float(f1_score(y,pred,average="macro",labels=range(num_classes),zero_division=0)),
        cm=confusion_matrix(y,pred,labels=range(num_classes)).tolist())

def run():
    from hashlib import sha256
    dest=Path(sys.argv[1])
    dest.mkdir()
    groups=np.array([r["source"] for r in rows])
    train=np.array([r["split"]=="train" for r in rows])
    assert set(groups[train])==set("PBNAR") and set(groups[~train])==set("KML")
    y=torch.tensor([labels.index(r["label"]) for r in rows])
    ce=nn.CrossEntropyLoss()
    with np.load("dataset/motion.npz") as z:
        assert z["manifest"].item()==sha256(Path("clips.csv").read_bytes()).hexdigest()
        xx=[torch.tensor(z[f"x{i}"],dtype=torch.float32) for i in range(5)]
        quality=z["quality"]
    with open(dest/"quality.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["id","frames","valid","width_m","hip_range","wrists","ankles"])
        for r,q in zip(rows,quality): w.writerow([r["id"],*q])
    results=[]
    history=[]
    for i,x in enumerate(xx):
        # Leave one original video out. Each training clip is predicted once per epoch.
        logits=torch.zeros(60,len(rows),num_classes)
        losses=[]
        for source in sorted(set(groups[train])):
            tr=train & (groups!=source)
            va=train & (groups==source)
            model=build(x.shape[1]*x.shape[2])
            opt=torch.optim.Adam(model.parameters(),lr=.001)
            curve=[]
            for ep in range(60):
                opt.zero_grad()
                loss=ce(model(x[tr]),y[tr])
                loss.backward()
                opt.step()
                curve.append(loss.item())
                with torch.no_grad(): logits[ep,va]=model(x[va])
            losses.append(curve)
        candidates=[]
        for ep in range(60):
            v=logits[ep,train]
            loss=ce(v,y[train]).item()
            s=scores(y[train].numpy(),v.numpy())
            history.append([i,ep+1,np.mean(losses,axis=0)[ep],loss,s["macro_f1"]])
            candidates.append(dict(model=i,epoch=ep+1,loss=loss,pred=v.argmax(1).tolist(),**s))
        rank=lambda r:(r["macro_f1"],-r["loss"])
        results.append(max(candidates,key=rank))
    best=max(results,key=rank)
    i=best["model"]
    x=xx[i]
    model=build(x.shape[1]*x.shape[2])
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    for _ in range(best["epoch"]):
        opt.zero_grad()
        loss=ce(model(x[train]),y[train])
        loss.backward()
        opt.step()
    torch.save(model.state_dict(),dest/"model.pt")
    with torch.no_grad(): p=model(x[~train]).softmax(1).numpy()
    summary=dict(validation=results,selected=i,epoch=best["epoch"],test=p.tolist(),
                 **scores(y[~train].numpy(),p))
    (dest/"metrics.json").write_text(json.dumps(summary,indent=2))
    with open(dest/"history.csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["model","epoch","train_loss","val_loss","val_f1"])
        w.writerows(history)
    print(summary)

if __name__=="__main__": run()
