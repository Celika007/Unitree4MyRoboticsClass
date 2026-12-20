"""Fit pinhole intrinsics from diverse views of a rigid printed chessboard."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def board_points(shape, square_mm):
    if min(shape)<3 or not np.isfinite(square_mm) or square_mm<=0:
        raise ValueError("请提供有效的内角点数量和实测格长")
    obj = np.zeros((np.prod(shape),3),np.float32)
    obj[:,:2] = np.mgrid[:shape[0],:shape[1]].T.reshape(-1,2)*square_mm/1000
    return obj


def printable(path):
    """Produce a vector target in physical units, with an independent scale check."""
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas
    width,height = landscape(A4)
    with Path(path).open("xb") as target:
        page = canvas.Canvas(target,pagesize=(width,height),invariant=1)
        page.setTitle("OpenMV | 9 x 6 inner corners | 20 mm | Z1")
        x,y = width/2-100*mm,height/2-70*mm
        for j in range(7):
            for i in range(10):
                if (i+j)%2==0:
                    page.rect(x+i*20*mm,y+j*20*mm,20*mm,20*mm,stroke=0,fill=1)
        page.setFont("Helvetica-Bold",11)
        page.drawString(x,height-14*mm,"OpenMV   /   9 x 6 inner corners   /   20 mm squares")
        page.setFont("Helvetica",10)
        page.drawRightString(width-x,height-14*mm,"A4 landscape   |   Print at 100%")
        page.setLineWidth(.2*mm)
        page.line(x,13*mm,x+100*mm,13*mm)
        for u in (x,x+100*mm):
            page.line(u,11*mm,u,15*mm)
        page.drawString(x+105*mm,12*mm,"100 mm    Check length after printing")
        page.showPage()
        page.save()


def sources(names):
    """Use only raw frames listed by the observer, never the annotated preview."""
    rotations = set()
    paths = []
    for name in names:
        root = Path(name)
        if root.is_dir():
            spec = json.loads((root/"frames.json").read_text())
            rotations.add(spec["meta"]["rotation_deg"])
            for row in spec["rows"]:
                filename = row["file"]
                if Path(filename).name!=filename or not filename.endswith(".png"):
                    raise ValueError("录像帧名异常")
                paths.append(root/filename)
        else:
            paths.append(root)
    if len(rotations)>1 or (rotations and any(not Path(p).is_dir() for p in names)):
        raise ValueError("请勿混用相机旋转方向不同或未知的录像和散图")
    return paths,next(iter(rotations),None)


def detect(paths, shape):
    views = []
    size = None
    for path in paths:
        gray = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if gray is None or (size and gray.shape[::-1]!=size):
            raise ValueError(f"图像无法读取或分辨率不一致 {path}")
        size = gray.shape[::-1]
        found,uv = cv2.findChessboardCornersSB(gray,shape,flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
        if found:
            views.append((str(path),uv.reshape(-1,2)))
    return size,views


def unique_views(views, size):
    # Same-board frames can be returned in opposite corner orders.
    unique = []
    for name,uv in views:
        if not np.isfinite(uv).all():
            continue
        if any(min(np.linalg.norm(uv-v,axis=1).mean(),np.linalg.norm(uv-v[::-1],axis=1).mean())
               <.025*min(size) for _,v in unique):
            continue
        unique.append((name,uv))
    return unique


def fit(views, size, shape, square_mm):
    obj = board_points(shape,square_mm)
    unique = unique_views(views,size)
    if len(unique)<8:
        raise ValueError(f"检出 {len(views)} 张，去重后仅 {len(unique)} 个视角。需要至少 8 个清晰的不同视角")
    frames = [np.asarray(uv,np.float32) for _,uv in unique]
    # Fit the production result using all views. Also score unseen views with
    # independently fitted intrinsics. Optimize only their extrinsics at test time.
    def calibrate(ids):
        rms,K,D,rv,tv = cv2.calibrateCamera([obj]*len(ids),[frames[i] for i in ids],size,None,None)
        if (not np.isfinite(rms) or not np.isfinite(D).all() or not np.isfinite(K).all()
                or not 0<K[0,2]<size[0] or not 0<K[1,2]<size[1]):
            raise ValueError("内参不稳定，请增加不同倾角、距离和图像边缘的样本")
        return rms,K,D,rv,tv
    rms,K,D,rv,tv = calibrate(range(len(frames)))
    normals = np.array([cv2.Rodrigues(r)[0][:,2] for r in rv])
    spread = np.rad2deg(np.arccos(np.clip(np.min(normals@normals.T),-1.,1.)))
    if spread<12.:
        raise ValueError("棋盘朝向变化不足，请绕水平轴和竖直轴分别倾斜棋盘")
    def error(pix,k,d,r,t):
        uv = cv2.projectPoints(obj,r,t,k,d)[0].reshape(-1,2)
        return float(np.sqrt(np.mean(np.sum((uv-pix)**2,axis=1))))
    per_view = [dict(file=name,rms_px=error(uv,K,D,r,t))
                for (name,uv),r,t in zip(unique,rv,tv)]
    scores = []
    for group in range(4):
        train = [i for i in range(len(frames)) if i%4!=group]
        _,k,d,_,_ = calibrate(train)
        for i in range(group,len(frames),4):
            ok,r,t = cv2.solvePnP(obj,frames[i],k,d)
            if not ok or t[2,0]<=0:
                raise ValueError("留出视角位姿解算失败")
            scores.append(dict(file=unique[i][0],fold=group,rms_px=error(frames[i],k,d,r,t)))
    return dict(size=list(size),K=K.tolist(),D=D.ravel().tolist(),rms_px=rms,
                corners=list(shape),square_mm=square_mm,detected=len(views),distinct=len(frames),
                spread_deg=float(spread),per_view=per_view,held_out=scores,
                held_out_p95_px=float(np.percentile([s["rms_px"] for s in scores],95)),
                intrinsics_only=True,control_valid=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images",nargs="*",help="照片或 --observe --record 生成的录像目录")
    p.add_argument("--corners",nargs=2,type=int,default=[9,6])
    p.add_argument("--square-mm",type=float)
    p.add_argument("--out",type=Path)
    p.add_argument("--board-pdf",type=Path,help="只输出 A4 横向 20 mm 格长的矢量棋盘")
    a = p.parse_args(argv)
    if a.board_pdf:
        if a.images or a.out or a.square_mm is not None or a.corners!=[9,6]:
            p.error("生成标准标定板只需 --board-pdf 文件名")
        printable(a.board_pdf)
        return
    if not a.images or not a.out or a.square_mm is None:
        p.error("需要图像、--square-mm 实测格长和 --out 新文件")
    if a.out.exists():
        p.error("标定输出已存在，请指定新的文件名")
    cv2.setNumThreads(1)
    try:
        shape = tuple(a.corners)
        board_points(shape,a.square_mm)
        paths,rotation = sources(a.images)
        size,views = detect(paths,shape)
        report = fit(views,size,shape,a.square_mm)
        report.update(input_count=len(paths),rotation_deg=rotation)
        content = json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)
        with a.out.open("x",encoding="utf-8") as f:
            f.write(content+"\n")
    except (ValueError,KeyError,OSError,cv2.error) as exc:
        p.error(str(exc))
    print(f"保留 {report['distinct']}/{len(paths)} 张，重投影 RMS {report['rms_px']:.3f} px，"
          f"留出视角 P95 {report['held_out_p95_px']:.3f} px。仅含内参，实机控制未启用。")


if __name__=="__main__":
    main()
