import base64, hashlib, hmac, io, json, os, secrets, time, uuid, threading
from datetime import datetime, timezone
from pathlib import Path
from fastapi import FastAPI, HTTPException, Depends, Header, UploadFile, File, Form
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image, ImageOps, ImageStat
from .db import connect, execute, init, STATE, ROOT
from ml.config import LABELS,DISPLAY,NAMES
from ml.inference import inventory,predict,ModelUnavailable
from contextlib import asynccontextmanager

DISCLAIMER="Research use only. Not a clinically validated diagnostic system. Model scores and heatmaps are not medical diagnoses."
CHECKPOINTS=Path(os.environ.get("MEDFUSION_CHECKPOINTS",ROOT/"checkpoints"))
IMAGES=STATE/"images";IMAGES.mkdir(exist_ok=True)
SECRET=os.environ.get("MEDFUSION_SECRET") or secrets.token_urlsafe(48)
MAX_BYTES=12*1024*1024;Image.MAX_IMAGE_PIXELS=18_000_000
INFERENCE_LOCK=threading.Lock()

@asynccontextmanager
async def lifespan(app):
    init();yield
app=FastAPI(title="MedFusion AI",version="0.1.0",lifespan=lifespan)

def now():return datetime.now(timezone.utc).isoformat()
def b64(data):return base64.urlsafe_b64encode(data).decode().rstrip("=")
def unb64(s):return base64.urlsafe_b64decode(s+"="*(-len(s)%4))
def password_hash(password,salt=None):
    salt=salt or secrets.token_hex(16);return salt+":"+hashlib.scrypt(password.encode(),salt=bytes.fromhex(salt),n=16384,r=8,p=1).hex()
def token(uid):
    a=b64(b'{"alg":"HS256","typ":"JWT"}');b=b64(json.dumps({"sub":uid,"exp":int(time.time()+3600)},separators=(",",":")).encode())
    return f"{a}.{b}."+b64(hmac.new(SECRET.encode(),f"{a}.{b}".encode(),hashlib.sha256).digest())
def current(authorization:str=Header(default="")):
    try:
        scheme,t=authorization.split(" ");a,b,c=t.split(".")
        if scheme.lower()!="bearer" or not hmac.compare_digest(c,b64(hmac.new(SECRET.encode(),f"{a}.{b}".encode(),hashlib.sha256).digest())):raise ValueError()
        payload=json.loads(unb64(b))
        if payload["exp"]<time.time():raise ValueError()
        with connect() as db:r=execute(db,"SELECT id,email,name,role FROM users WHERE id=?",(payload["sub"],)).fetchone()
        if r:return dict(r)
    except Exception:pass
    raise HTTPException(401,"Please sign in.")
def audit(db,user,action,target):execute(db,"INSERT INTO audit VALUES (?,?,?,?,?)",(uuid.uuid4().hex,user["id"],action,target,now()))
class Register(BaseModel):
    name:str=Field(min_length=1,max_length=80);email:str=Field(min_length=5,max_length=254);password:str=Field(min_length=10,max_length=128)
class Login(BaseModel):
    email:str=Field(max_length=254);password:str=Field(max_length=128)
class Review(BaseModel):
    decision:str;comment:str=Field(min_length=1,max_length=2000)
@app.get("/api/health")
def health():return {"status":"ok","research_only":True,"notice":DISCLAIMER}
@app.get("/api/models")
def models():return inventory(CHECKPOINTS)
@app.post("/api/register")
def register(data:Register):
    email=data.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:raise HTTPException(422,"Valid email required")
    uid=uuid.uuid4().hex
    with connect() as db:
        if execute(db,"SELECT id FROM users WHERE email=?",(email,)).fetchone():raise HTTPException(409,"Account exists")
        execute(db,"INSERT INTO users VALUES (?,?,?,?,?)",(uid,email,data.name.strip(),password_hash(data.password),"researcher"))
    return {"token":token(uid)}
@app.post("/api/login")
def login(data:Login):
    with connect() as db:r=execute(db,"SELECT * FROM users WHERE email=?",(data.email.strip().lower(),)).fetchone()
    if not r or not hmac.compare_digest(r["password"],password_hash(data.password,r["password"].split(":")[0])):raise HTTPException(401,"Invalid credentials")
    return {"token":token(r["id"])}
@app.get("/api/me")
def me(user=Depends(current)):return user
def get_row(aid,user):
    with connect() as db:r=execute(db,"SELECT * FROM analyses WHERE id=?",(aid,)).fetchone()
    if not r or (r["owner"]!=user["id"] and user["role"]!="specialist"):raise HTTPException(404,"Analysis not found")
    return dict(r)
def serialize(row):
    r=dict(row);r["result"]=json.loads(r["result"]);r["review"]=json.loads(r["review"]) if r["review"] else None;return r
@app.get("/api/analyses")
def analyses(user=Depends(current)):
    with connect() as db:
        rows=execute(db,"SELECT * FROM analyses WHERE owner=? ORDER BY created DESC",(user["id"],)).fetchall()
    return [serialize(r) for r in rows]
@app.get("/api/reviews")
def reviews(user=Depends(current)):
    if user["role"]!="specialist":raise HTTPException(403,"Specialist role required")
    with connect() as db:rows=execute(db,"SELECT * FROM analyses WHERE review IS NULL ORDER BY created DESC").fetchall()
    return [serialize(r) for r in rows]
@app.get("/api/analyses/{aid}")
def detail(aid:str,user=Depends(current)):return serialize(get_row(aid,user))

def validated_image(raw):
    if len(raw)>MAX_BYTES:raise HTTPException(413,"Image exceeds 12 MB.")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ("JPEG","PNG"):raise ValueError("Unsupported image format")
            if im.width<128 or im.height<128 or im.width*im.height>18_000_000:raise ValueError("Unsupported dimensions")
            im.load();im=ImageOps.exif_transpose(im).convert("RGB")
            if ImageStat.Stat(im.convert("L")).stddev[0]<4:raise ValueError("Image lacks sufficient variation")
            im.thumbnail((2048,2048));return im
    except Exception:raise HTTPException(422,"Invalid, unsupported, or low-quality image. Use a JPEG or PNG at least 128 × 128.")
@app.post("/api/analyses")
def analyze(modality:str=Form(...),confirmed:bool=Form(...),image:UploadFile=File(...),user=Depends(current)):
    if modality not in LABELS or not confirmed:raise HTTPException(422,"Confirm a supported imaging modality.")
    im=validated_image(image.file.read(MAX_BYTES+1))
    if not inventory(CHECKPOINTS)[modality]["available"]:raise HTTPException(503,"Model unavailable. Train and install an evaluated MedFusion-Net checkpoint.")
    try:
        with INFERENCE_LOCK:result,heatmap=predict(im,modality,CHECKPOINTS)
    except (ModelUnavailable,ImportError):raise HTTPException(503,"Model runtime or checkpoint unavailable.")
    except Exception:raise HTTPException(500,"Inference failed; no prediction generated.")
    aid=uuid.uuid4().hex
    im.save(IMAGES/(aid+".png"));heatmap.save(IMAGES/(aid+"-heat.png"))
    with connect() as db:
        execute(db,"INSERT INTO analyses VALUES (?,?,?,?,?,?,?)",(aid,user["id"],modality,now(),result["status"],json.dumps(result),None));audit(db,user,"analysis_created",aid)
    return serialize(get_row(aid,user))
@app.get("/api/analyses/{aid}/image/{kind}")
def artifact(aid:str,kind:str,user=Depends(current)):
    get_row(aid,user)
    if kind not in ("original","heatmap"):raise HTTPException(404)
    p=IMAGES/(aid+("-heat.png" if kind=="heatmap" else ".png"))
    if not p.is_file():raise HTTPException(404)
    return FileResponse(p,media_type="image/png",headers={"Cache-Control":"no-store"})
@app.delete("/api/analyses/{aid}")
def delete(aid:str,user=Depends(current)):
    r=get_row(aid,user)
    if r["owner"]!=user["id"]:raise HTTPException(403)
    with connect() as db:execute(db,"DELETE FROM analyses WHERE id=?",(aid,));audit(db,user,"analysis_deleted",aid)
    for p in (IMAGES/(aid+".png"),IMAGES/(aid+"-heat.png")):p.unlink(missing_ok=True)
    return {"deleted":True}
@app.post("/api/analyses/{aid}/review")
def review(aid:str,data:Review,user=Depends(current)):
    if user["role"]!="specialist":raise HTTPException(403)
    get_row(aid,user)
    if data.decision not in ("agree","disagree","uncertain"):raise HTTPException(422)
    r={"decision":data.decision,"comment":data.comment,"reviewer":user["name"],"date":now()}
    with connect() as db:execute(db,"UPDATE analyses SET review=? WHERE id=?",(json.dumps(r),aid));audit(db,user,"review",aid)
    return r
@app.get("/api/analyses/{aid}/report")
def report(aid:str,user=Depends(current)):
    from reportlab.pdfgen import canvas
    from reportlab.lib.utils import ImageReader
    r=serialize(get_row(aid,user));p=r["result"];buf=io.BytesIO();c=canvas.Canvas(buf,pagesize=(595,842))
    c.setFont("Helvetica-Bold",25);c.drawString(39,790,"MedFusion AI")
    c.setFont("Helvetica",11);c.drawString(39,765,"Medical image classification | Research report")
    y=730
    for line in [f"Analysis: {aid}",f"Date: {r['created'][:19]} UTC",f"Modality: {NAMES[r['modality']]}",f"Status: {r['status']}",f"Prediction: {p['prediction'] or 'Abstained'}",f"Model confidence: {p['confidence']:.1%}",f"Model: {p['model_version']}"]:
        c.drawString(39,y,line);y-=19
    for i,k in enumerate([".png","-heat.png"]):
        f=IMAGES/(aid+k)
        if f.exists():c.drawImage(ImageReader(str(f)),39+i*260,345,245,200,preserveAspectRatio=True,anchor="c")
    c.drawString(39,327,"Original image");c.drawString(299,327,"Grad-CAM overlay")
    y=300
    for score in p["scores"]:c.drawString(39,y,f"{score['label']}: {score['score']:.2%}");y-=15
    c.drawString(39,y-8,"Review: "+(r["review"]["decision"] if r["review"] else "Not reviewed"))
    c.setFont("Helvetica-Bold",10);c.drawString(39,70,"Research use only — not a medical diagnosis.")
    c.setFont("Helvetica",9);c.drawString(39,56,"Heatmaps indicate model influence, not verified disease location.")
    c.showPage();c.save();buf.seek(0)
    return StreamingResponse(buf,media_type="application/pdf",headers={"Content-Disposition":f'attachment; filename="medfusion-{aid[:8]}.pdf"'})
app.mount("/",StaticFiles(directory=ROOT/"dist",html=True),name="frontend")
