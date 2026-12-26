import os,tempfile,unittest,io,csv
from pathlib import Path
from PIL import Image,ImageDraw
os.environ["MEDFUSION_STATE"]=tempfile.mkdtemp(prefix="mf-test-")
os.environ["MEDFUSION_CHECKPOINTS"]=tempfile.mkdtemp(prefix="mf-models-")
from fastapi.testclient import TestClient
from backend.app import app,validated_image
from ml.data import prepare
from ml.config import LABELS
from ml.inference import inventory

def fixture(i=1):
    im=Image.new("RGB",(160,160),(35,48,62));d=ImageDraw.Draw(im);d.rectangle((10+i,10,80+i,125),fill=(180,140,100));f=io.BytesIO();im.save(f,format="PNG");return f.getvalue()

class ApplicationTests(unittest.TestCase):
    def test_api_and_safe_unavailable_state(self):
        with TestClient(app) as c:
            self.assertEqual(c.get("/").status_code,200)
            self.assertEqual(c.get("/api/health").json()["status"],"ok")
            self.assertFalse(any(x["available"] for x in c.get("/api/models").json().values()))
            self.assertEqual(c.get("/api/analyses").status_code,401)
            reg=c.post("/api/register",json={"name":"Test researcher","email":"test@example.org","password":"fixture-password"});self.assertEqual(reg.status_code,200)
            self.assertEqual(c.post("/api/login",json={"email":"test@example.org","password":"wrong"}).status_code,401)
            token=c.post("/api/login",json={"email":"test@example.org","password":"fixture-password"}).json()["token"];h={"Authorization":"Bearer "+token}
            self.assertEqual(c.get("/api/me",headers=h).json()["role"],"researcher")
            self.assertEqual(c.get("/api/analyses",headers=h).json(),[])
            self.assertEqual(c.get("/api/reviews",headers=h).status_code,403)
            fields={"modality":"brain_mri","confirmed":"true"}
            self.assertEqual(c.post("/api/analyses",headers=h,data=fields,files={"image":("test.png",b"not an image","image/png")}).status_code,422)
            self.assertEqual(c.post("/api/analyses",headers=h,data=fields,files={"image":("test.png",fixture(),"image/png")}).status_code,503)
            self.assertEqual(c.post("/api/analyses",headers=h,data={**fields,"confirmed":"false"},files={"image":("test.png",fixture(),"image/png")}).status_code,422)
            self.assertEqual(c.get("/api/analyses",headers=h).json(),[])
            self.assertEqual(c.get("/api/analyses/unknown/report",headers=h).status_code,404)
    def test_manifest_dedup_and_splits(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            for label_index,label in enumerate(LABELS["brain_mri"]):
                folder=root/"Training"/label;folder.mkdir(parents=True)
                for i in range(5):(folder/f"{label}-{i}.png").write_bytes(fixture(label_index*20+i))
            (root/"Training"/"glioma"/"duplicate.png").write_bytes(fixture(0))
            manifest=prepare(root,"brain_mri",root/"manifest.csv")
            with manifest.open() as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),20)
            self.assertEqual(len({r["sha256"] for r in rows}),20)
            self.assertEqual({r["split"] for r in rows},{"train","val","test"})
            self.assertEqual(len({(r["group"],r["split"]) for r in rows}),20)
    def test_invalid_image(self):
        with self.assertRaises(Exception):validated_image(b"bad")
        self.assertEqual(validated_image(fixture()).size,(160,160))
    def test_inventory_empty(self):
        with tempfile.TemporaryDirectory() as d:self.assertFalse(any(x["available"] for x in inventory(d).values()))

class ModelTests(unittest.TestCase):
    def test_tensor_shapes(self):
        try:import torch
        except ImportError:self.skipTest("PyTorch is not installed in this environment")
        from ml.model import MedFusionNet
        model=MedFusionNet().eval()
        for m,labels in LABELS.items():
            with torch.no_grad():self.assertEqual(tuple(model(torch.rand(2,3,224,224),m).shape),(2,len(labels)))
if __name__=="__main__":unittest.main()
