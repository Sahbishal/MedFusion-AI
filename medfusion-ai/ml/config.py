from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "brain_mri": ["glioma", "meningioma", "pituitary", "notumor"],
    "chest_xray": ["NORMAL", "PNEUMONIA"],
    "retina": ["0", "1", "2", "3", "4"],
    "dermoscopy": ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
}
DISPLAY = {
    "brain_mri": ["Glioma", "Meningioma", "Pituitary tumor", "No tumor"],
    "chest_xray": ["Normal", "Pneumonia"],
    "retina": ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"],
    "dermoscopy": ["Actinic keratoses", "Basal cell carcinoma", "Benign keratosis-like lesion", "Dermatofibroma", "Melanoma", "Melanocytic nevus", "Vascular lesion"],
}
NAMES = {"brain_mri":"Brain MRI", "chest_xray":"Chest X-ray", "retina":"Retinal fundus", "dermoscopy":"Dermoscopy"}
SIZE = 224
