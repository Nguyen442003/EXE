from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np, cv2
from detect_cam import detect_sign_from_frame
from io import BytesIO
from PIL import Image

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    image = Image.open(BytesIO(contents)).convert("RGB")
    frame = np.array(image)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    label = detect_sign_from_frame(frame)
    return {"label": label}

from detect_cam import get_current_text

@app.get("/text/")
def get_text():
    return {"text": get_current_text()}

from detect_cam import delete_last_character

@app.post("/text/delete")
def delete_character():
    delete_last_character()
    return {"message": "Deleted"}


from detect_cam import reset_text

@app.post("/text/reset")
def reset():
    reset_text()
    return {"message": "Reset thành công"}