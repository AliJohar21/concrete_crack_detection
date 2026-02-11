from fastapi import FastAPI, File, UploadFile
from PIL import Image
import io
from .inference import CrackInference

app = FastAPI(title="Concrete Crack Detection API")

# Initialize inference engine
predictor = CrackInference(model_path="models/best_model.pth")

@app.post("/predict")
async def predict_crack(file: UploadFile = File(...)):
    # Read uploaded file as PIL Image
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    
    # Run prediction
    result = predictor.predict(image)
    return result

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)